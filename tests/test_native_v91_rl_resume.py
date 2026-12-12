"""End-to-end continuous vs paused-and-resumed V9.1.1 RL test with full spatial + AdaFace mocks."""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as Box

import numpy as np
from PIL import Image
import pytest
import torch

from src.pose_control.native_faceid.contracts import FACEID_SCHEMA
from src.pose_control.qwen21_full.native_rl import cli, pose_worker, rewards, spatial_worker
from src.pose_control.qwen21_full.native_rl.backend_protocol import PreparedCondition
from src.pose_control.qwen21_full.native_rl.objective import transition
from src.pose_control.qwen21_full.native_rl.policy_profiles import build_optimizer, resolve_policy_profile, select_catalog_parameters
from src.pose_control.qwen21_full.native_rl.runner import Replay
from src.pose_control.qwen21_full.native_v62.training.config import stage_preset
from src.pose_control.qwen21_full.native_v91 import ARCHITECTURE, ControlConfigV91
from src.pose_control.qwen21_full.native_v91.training import ParameterCatalogV91, TrainingConfigV91


@pytest.mark.parametrize('with_spatial,with_adaface', [(False, False), (True, True)])
def test_v91_cli_resume_mid_batch_matches_ten_continuous_updates(tmp_path, monkeypatch, with_spatial, with_adaface):
    from src.evaluation import native_kprpe

    # Build lightweight V9.1.1 SFT checkpoint file so load_v91_sft_checkpoint verifies SHA256 strictly
    sft_path = tmp_path / 'v911_sft.pt'

    class FakeRuntime(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base = Box(
                body=torch.nn.Module(),
                encoder=torch.nn.Module(),
            )
            self.base.body.output_heads = torch.nn.Linear(2, 1, bias=False)
            self.poselink = torch.nn.Module()
            self.poselink.output_heads = torch.nn.Linear(2, 1, bias=False)
            self.interaction_head = torch.nn.Module()
            self.interaction_head.output_heads = torch.nn.Linear(2, 1, bias=False)
            self.contact_hand_adapter = torch.nn.Module()
            self.contact_hand_adapter.encoder = torch.nn.Linear(2, 2, bias=False)
            self.contact_hand_adapter.output = torch.nn.Linear(2, 1, bias=False)
            self.faceid_adapter = torch.nn.Module()
            self.faceid_adapter.resampler = torch.nn.Linear(2, 2, bias=False)
            self.faceid_adapter.attention = torch.nn.Module()
            self.faceid_adapter.attention.output_heads = torch.nn.Linear(2, 1, bias=False)
            self.faceid_adapter.attention.semantic_gate = torch.nn.Linear(2, 1, bias=False)
            # Keep deterministic initial values
            for name, p in self.named_parameters():
                if 'encoder' in name or 'resampler' in name:
                    p.requires_grad_(False)
                else:
                    torch.nn.init.constant_(p, 0.1)

        def named_parameters(self, prefix: str = '', recurse: bool = True, remove_duplicate: bool = True):
            for mod_name, mod in (
                ('base.body.output_heads', self.base.body.output_heads),
                ('poselink.output_heads', self.poselink.output_heads),
                ('interaction_head.output_heads', self.interaction_head.output_heads),
                ('contact_hand_adapter.encoder', self.contact_hand_adapter.encoder),
                ('contact_hand_adapter.output', self.contact_hand_adapter.output),
                ('faceid_adapter.resampler', self.faceid_adapter.resampler),
                ('faceid_adapter.attention.output_heads', self.faceid_adapter.attention.output_heads),
                ('faceid_adapter.attention.semantic_gate', self.faceid_adapter.attention.semantic_gate),
            ):
                for k, p in mod.named_parameters(prefix=mod_name):
                    yield k, p

        def named_parameter_groups(self):
            return {
                'native_body': [(k, p) for k, p in self.base.body.output_heads.named_parameters(prefix='base.body.output_heads')],
                'poselink_heads': [(k, p) for k, p in self.poselink.output_heads.named_parameters(prefix='poselink.output_heads')],
                'interaction_heads': [(k, p) for k, p in self.interaction_head.output_heads.named_parameters(prefix='interaction_head.output_heads')],
                'contact_hand': [
                    *self.contact_hand_adapter.encoder.named_parameters(prefix='contact_hand_adapter.encoder'),
                    *self.contact_hand_adapter.output.named_parameters(prefix='contact_hand_adapter.output'),
                ],
                'face_id_core': list(self.faceid_adapter.resampler.named_parameters(prefix='faceid_adapter.resampler')),
                'face_id': [
                    *self.faceid_adapter.attention.output_heads.named_parameters(prefix='faceid_adapter.attention.output_heads'),
                    *self.faceid_adapter.attention.semantic_gate.named_parameters(prefix='faceid_adapter.attention.semantic_gate'),
                ],
            }

        def state_dict(self, *args, **kwargs):
            return {k: p.detach().clone() for k, p in self.named_parameters()}

        def load_state_dict(self, sd, strict: bool = True):
            own = dict(self.named_parameters())
            for k, v in sd.items():
                own[k].data.copy_(v)

        def checkpoint_payload(self, *, metadata):
            return {
                'architecture': ARCHITECTURE,
                'runtime_config': {'faceid_schema': FACEID_SCHEMA},
                'state_dict': self.state_dict(),
                'metadata': {**metadata, 'completed_updates': 20},
                'training_state': {'stage_update': 20, 'config': {'stage': {'stage_id': 'S3'}}},
            }

    init_rt = FakeRuntime()
    torch.save(init_rt.checkpoint_payload(metadata={'phase': 'faceid-sft'}), sft_path)
    sft_sha = hashlib.sha256(sft_path.read_bytes()).hexdigest()

    cfg = TrainingConfigV91(
        stage=stage_preset('S3'),
        initialization={'path': str(sft_path), 'sha256': sft_sha},
        antelope_dir='/data/antelopev2',
        qwen_condition_profile='dual_4ref',
        seed=42,
        generation_seed=47,
        diagnostics=True,
        policy_profile='joint-heads',
        control_config_v91=ControlConfigV91.v91_default(),
    )

    records = [
        dict(source_id=source, index=0, pair_id=source, role=role, eligible=True)
        for source, role in (('a', 'train'), ('b', 'train'), ('c', 'validation'))
    ]
    source = Box(
        records=records,
        signature='bound-v91-data',
        datasets={r['source_id']: Box(rows=[r]) for r in records},
        conditions={(r['source_id'], 0): ({'sha256': r['source_id']}, {}) for r in records},
    )

    class FakeBackend:
        architecture = ARCHITECTURE

        def __init__(self, config, dataset, *, saved, purpose, **kwargs):
            self.config = config
            self.device = torch.device('cpu')
            self.runtime = FakeRuntime()
            self.runtime.load_state_dict(saved['state_dict'], strict=True)
            self.catalog = ParameterCatalogV91(self.runtime)
            self.identity = {'code': 'v91-test', 'qwen': 'frozen'}
            self.pipe = Box(vae=Box(to=lambda _: None), transformer=torch.nn.Module())
            self.profile_spec = None
            self.selected_groups = None

        def load_policy(self, checkpoint_ref=None, *, saved=None):
            return self.runtime

        def restore_checkpoint(self, payload, *, optimizer, selector, identity):
            return None

        def parameter_catalog(self):
            return self.catalog

        def configure_trainable_parameters(
            self,
            profile='joint-heads',
            *,
            scene='dual',
            training=True,
            interaction_eligible=True,
            train_semantic_gate=False,
            train_hand_gate=False,
            branch_lrs=None,
            lr_override=None,
        ):
            spec = resolve_policy_profile(
                profile,
                scene=scene,
                interaction_eligible=interaction_eligible,
                hand_enabled=True,
                faceid_enabled=True,
                train_semantic_gate=train_semantic_gate,
                train_hand_gate=train_hand_gate,
                branch_lrs=branch_lrs,
            )
            active_names, active, param_groups = select_catalog_parameters(
                self.catalog, spec, training=training, lr_override=lr_override
            )
            active_ids = {id(p) for p in active}
            frozen = [p for p in self.catalog.parameters.values() if id(p) not in active_ids]
            optimizer = build_optimizer(param_groups) if training else None
            self.profile_spec = spec
            return spec, active_names, active, frozen, optimizer

        def prepare_condition(self, source, index=0, route=None, **kwargs):
            key = source if isinstance(source, tuple) else (source, index)
            return PreparedCondition(
                key=key,
                pair_id=key[0],
                profile='dual_4ref',
                scene_kind='dual',
                sample={},
                batch={},
                pair={'condition_sha256': key[0]},
                options=Box(identity=False),
                base_options=Box(identity=False),
                poselink_strength=1.0,
                condition_fingerprint=f'cond:{key[0]}',
                control_config_fingerprint='ctrl:v91_default',
                person_binding=((0, 'p0', 0), (1, 'p1', 1)),
                hand_condition_identity={'schema': 'contact_hand_v3'},
                faceid_cache_identity={'faceid_schema': FACEID_SCHEMA},
            )

        def generate(self, cond, seed, *, steps, stochastic=False, sde_step=None, noise_level=0.0, observer=None, report=None):
            image = Image.new('RGB', (1, 1), (seed % 256, 0, 0))
            if not stochastic:
                return image, None
            init = torch.ones(1, 2)
            vel = self._vel(init)
            action, log_prob, _, _ = transition(
                init, vel.detach(), 0.7, 0.5, generator=torch.Generator().manual_seed(seed)
            )
            return image, Replay(
                init, action, log_prob, 700.0, 0.7, 0.5,
                condition_fingerprint=cond.condition_fingerprint,
                control_config_fingerprint=cond.control_config_fingerprint,
                person_binding=cond.person_binding,
                faceid_cache_identity=cond.faceid_cache_identity,
                hand_condition_identity=cond.hand_condition_identity,
                sde_step=sde_step or 4,
                sde_config={'steps': steps, 'sde_step': sde_step or 4, 'noise_level': noise_level},
            )

        def _vel(self, x):
            rt = self.runtime
            return (
                rt.base.body.output_heads(x)
                + rt.poselink.output_heads(x)
                + rt.interaction_head.output_heads(x)
                + rt.contact_hand_adapter.output(x)
                + rt.faceid_adapter.attention.output_heads(x)
            ).expand(1, 2)

        def predict_velocity(self, cond, latent, timestep=None, *, observer=None):
            return self._vel(latent)

        def build_reference(self, params=None, *, storage_device=None):
            from src.pose_control.qwen21_full.native_rl.runner import FrozenReference
            target_params = params
            if target_params is None:
                target_params = [p for p in self.runtime.parameters() if p.requires_grad]
            return FrozenReference(target_params)

        def checkpoint_payload(self, *, metadata):
            return self.runtime.checkpoint_payload(metadata=metadata)

    class Worker:
        def __init__(self, *args, **kwargs):
            self.identity = {'environment': 'test'}

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

    class Bank:
        def __init__(self, *args, **kwargs):
            self.spatial = kwargs.get('spatial')
            self.adaface = kwargs.get('identity') is not None

        def score(self, target, image):
            assert self.adaface == target.adaface
            value = image.getpixel((0, 0))[0] / 255.0
            if with_spatial:
                return {'pose': value, 'identity': 0.8, 'hands': 0.6, 'binding': 0.9, 'layout': 0.8}, {
                    'pck_002': value,
                    'id_eligible': 2,
                    'id_missing': 0,
                }
            return {'pose': value}, {'pck_002': value, 'id_eligible': 0, 'id_missing': 0}

    calls = []

    class VisualWorker(Worker):
        @classmethod
        def from_args(cls, args):
            return cls()

        def score_group(self, target, paths):
            calls.append(len(paths))
            results = []
            for i, path in enumerate(paths):
                with Image.open(path['path'] if isinstance(path, dict) else path) as image:
                    reward = (image.getpixel((0, 0))[0] % 37) / 36.0
                    results.append({'id': i, 'reward': reward, 'face_consistency': reward, 'hand_anatomy': reward})
            return results

    monkeypatch.setattr(cli, '_settings', lambda args: (cfg, cfg.stage.routes[0]))
    monkeypatch.setattr(cli, '_backend_for', lambda *a: (lambda _: source, FakeBackend, ARCHITECTURE))
    monkeypatch.setattr(
        cli,
        '_targets',
        lambda bank, data, chosen, background, **kw: (
            {
                (r['source_id'], 0): (
                    Box(
                        identities=(True, True) if with_spatial else (),
                        adaface=with_adaface and r['role'] == 'train',
                        contacts=(),
                        background_status='absent',
                        spatial=Box(
                            prompt_sha256='fixed-prompt',
                            record=lambda: {'prompt_sha256': 'fixed-prompt'},
                        ),
                    ),
                )
                for r in chosen
            },
            [],
            {(r['source_id'], 0): {'driver_rgb_sha256': r['source_id']} for r in chosen},
        ),
    )
    monkeypatch.setattr(rewards, 'evaluator_assets', lambda _: [])
    monkeypatch.setattr(native_kprpe, 'recognition_assets', lambda *_: [])
    monkeypatch.setattr(native_kprpe, 'KPRPEIdentityMetric', lambda *_: object())
    monkeypatch.setattr(rewards, 'ImageRewardBank', Bank)
    monkeypatch.setattr(pose_worker, 'SDPoseWorker', Worker)
    monkeypatch.setattr(spatial_worker, 'SpatialWorker', VisualWorker)

    def run(name, *, pause=None, checkpoint=None):
        reward_flags = (
            ['--spatial-model', 'simulated-model', '--spatial-mode', 'face-id-hand', '--reward-profile', 'v911_dual']
            if with_spatial
            else ['--pose-only']
        )
        if with_adaface:
            reward_flags.extend(('--adaface-model', 'adaface-model', '--adaface-rpe-extension', 'rpe-extension'))
        args = cli._arguments(
            [
                'check-data', '--config', 'dummy.json', '--updates', '10',
                '--group-size', '2', '--groups-per-update', '2',
                '--replay-epochs', '2', '--validate-every', '3',
                '--policy-profile', 'joint-heads', '--sde-preset', 'distributed',
                *reward_flags,
            ]
        )
        args.output, args.stop_after_updates = tmp_path / name, pause
        args.action = 'resume' if checkpoint else 'train'
        args.checkpoint = Path(checkpoint['path']) if checkpoint else None
        with ExitStack() as stack:
            cli._run(args, stack)
        return json.loads((args.output / 'summary.json').read_text(encoding='utf8'))

    continuous = run('continuous')
    continuous_calls = calls.copy()
    calls.clear()
    first = run('paused', pause=5)
    second = run('resumed', checkpoint=first['checkpoint'])
    assert first['stop'] == 'paused' and first['optimizer_updates'] == 5
    keys = ['optimizer_updates', 'rollout_batches', 'generated_images', 'replayed_transitions']
    assert [second[k] for k in keys] == [continuous[k] for k in keys]
    assert second['baseline'] == continuous['baseline']

    clean, restored = [torch.load(r['checkpoint']['path'], weights_only=True) for r in (continuous, second)]
    for name in clean['state_dict']:
        torch.testing.assert_close(clean['state_dict'][name], restored['state_dict'][name], rtol=0, atol=0)
    assert calls == continuous_calls

    if with_spatial:
        manifest = json.loads((tmp_path / 'continuous' / 'run.json').read_text(encoding='utf8'))
        assert manifest['settings']['reward_profile'] == 'v911_dual'
        assert manifest['settings']['spatial_mode'] == 'face-id-hand'
        assert manifest['weights']['identity'] == pytest.approx(0.20)
        assert manifest['weights']['spatial_face'] == pytest.approx(0.10)
        assert manifest['weights']['spatial_hand'] == pytest.approx(0.15)
        assert 'spatial_interaction' not in manifest['weights']
        # Confirm per-branch gradient telemetry was recorded across all enabled branches
        replay_files = sorted((tmp_path / 'continuous').glob('rollout-*/replay.json'))
        assert replay_files
        last_update = json.loads(replay_files[-1].read_text(encoding='utf8'))['replay'][-1]
        for branch in ('body', 'poselink', 'interaction', 'hand', 'faceid'):
            assert branch in last_update['grad_norm_by_branch']
            assert last_update['grad_norm_by_branch'][branch] > 0.0
