"""Opt-in RegionFM on explicitly vetted Native V7 training pairs."""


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
        condition = data.conditions[key][0]
        meta = data.sample(*key)['local_condition_v4'].metadata[0]
        if (condition['sha256'] != entry.get('condition_sha256')
                or meta['driver_rgb_sha256'] != entry.get('target_rgb_sha256')):
            raise ValueError('RegionFM pair condition or target RGB SHA changed')
        keys.append(key)
    return keys, reference


def region_fm_loss(backend, route, keys, *, seed, update):
    import torch
    from ..native_v62.training.data import route_options
    from ..region_objective import region_eligibility, regional_micro_loss

    sample, batch, pair = backend.pair(*keys[update % len(keys)])
    regional = batch['spatial_weights_v5']['regional']
    eligible = region_eligibility(regional)
    counts = {'velocity': 1, **{'region_' + name: int(ok) for name, ok in eligible.items()}}
    generator = torch.Generator(device=backend.device).manual_seed((seed + update + 0x52464D) % (2**63))
    sigma = torch.rand((1,), device=backend.device, generator=generator).clamp(.001, .999)
    target = pair['target_latent']
    noise = torch.randn(target.shape, device=backend.device, dtype=target.dtype, generator=generator)
    options, base = route_options(route, sample['native_scene_kind'])
    prediction, velocity, coverage, _ = backend.forward(batch, pair, route, sigma, noise, options, base)
    loss, _ = regional_micro_loss(prediction, velocity, coverage, regional, 'region_balanced_v1', counts)
    return loss
