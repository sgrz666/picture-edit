"""Opt-in RegionFM on explicitly vetted Native V7 training pairs."""

import random


def bind_region_fm(path, data, training_rows):
    from ..native_v62.training.io import read_json_ref

    manifest, reference = read_json_ref({'path': str(path.resolve())})
    entries = manifest.get('pairs')
    if manifest.get('schema') != 'native_rl_region_fm_v1' or not isinstance(entries, list) or not entries:
        raise ValueError('RegionFM needs a nonempty reviewed Source A pair manifest')
    eligible = {(row['source_id'], row['index']): row for row in training_rows}
    keys = []
    for entry in entries:
        key = entry['source'], entry['index']
        if (type(key[1]) is not int or key not in eligible or key in keys
                or entry.get('source_a_appearance_ok') is not True or entry.get('source_a_background_ok') is not True
                or not eligible[key].get('region_eligible', {}).get('background')):
            raise ValueError('RegionFM pair needs unique training membership and vetted Source A regional support')
        condition_ref, condition_spec = data.conditions[key]
        sample = data.sample(*key)
        dual_source = (sample.get('source_bank_v5') is not None
                       or (isinstance(condition_spec, dict) and condition_spec.get('profile') == 'dual_source_5ref'))
        if dual_source and entry.get('source_b_appearance_ok') is not True:
            raise ValueError('RegionFM dual-source pair requires vetted Source B appearance support')
        meta = sample['local_condition_v4'].metadata[0]
        if (condition_ref['sha256'] != entry.get('condition_sha256')
                or meta['driver_rgb_sha256'] != entry.get('target_rgb_sha256')):
            raise ValueError('RegionFM pair condition or target RGB SHA changed')
        keys.append(key)
    return keys, reference


def region_fm_batch_keys(keys, *, seed, update, pairs_per_update=1):
    """Deterministically select epoch-shuffled RegionFM pairs for an update."""
    if not keys or pairs_per_update < 1:
        raise ValueError('RegionFM requires nonempty vetted keys and positive pairs_per_update')
    n = len(keys)
    selected = []
    start = update * pairs_per_update
    for step in range(start, start + pairs_per_update):
        epoch, offset = divmod(step, n)
        order = list(range(n))
        if n > 1:
            random.Random((seed ^ (epoch * 0x9E3779B1) ^ 0x52464D) & ((1 << 63) - 1)).shuffle(order)
        selected.append(keys[order[offset]])
    return selected


def region_fm_pair_loss(backend, route, key, *, seed, update, slot=0):
    import torch
    from ..native_v62.training.data import route_options
    from ..region_objective import region_eligibility, regional_micro_loss

    sample, batch, pair = backend.pair(*key)
    regional = batch['spatial_weights_v5']['regional']
    eligible = region_eligibility(regional)
    counts = {'velocity': 1, **{'region_' + name: int(ok) for name, ok in eligible.items()}}
    generator = torch.Generator(device=backend.device).manual_seed((seed + update * 1009 + slot * 31 + 0x52464D) % (2**63))
    sigma = torch.rand((1,), device=backend.device, generator=generator).clamp(.001, .999)
    target = pair['target_latent']
    noise = torch.randn(target.shape, device=backend.device, dtype=target.dtype, generator=generator)
    options, base = route_options(route, sample['native_scene_kind'])
    prediction, velocity, coverage, _ = backend.forward(batch, pair, route, sigma, noise, options, base)
    loss, _ = regional_micro_loss(prediction, velocity, coverage, regional, 'region_balanced_v1', counts)
    return loss


def region_fm_loss(backend, route, keys, *, seed, update):
    key = region_fm_batch_keys(keys, seed=seed, update=update, pairs_per_update=1)[0]
    return region_fm_pair_loss(backend, route, key, seed=seed, update=update, slot=0)
