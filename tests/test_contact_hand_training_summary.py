from scripts.eval.summarize_contact_hand_training import final_feature_cache, summarize_diagnostics


def test_final_feature_cache_parser_handles_spaces():
    assert final_feature_cache("update=1 feature_cache={'miss': 48, 'hit': 752}\n") == {"miss": 48, "hit": 752}


def test_training_summary_reports_windows_regions_gates_and_vram():
    rows = [
        {"update": 1, "loss": 2., "grad": 1., "region_losses": {"hand": 1., "wrist": .5},
         "module_gradients": {"output": 1.}, "diagnostics": {"layers": {"0": {
             "gate_means": [.2] * 5, "injection": .8, "residual_rms": .1}}}, "vram": {"allocated_gib": 10.}},
        {"update": 2, "loss": 1., "grad": .5, "region_losses": {"hand": .4, "wrist": .2},
         "module_gradients": {"output": .5}, "diagnostics": {"layers": {"0": {
             "gate_means": [.4] * 5, "injection": .9, "residual_rms": .3}}}, "vram": {"allocated_gib": 12.}},
    ]
    result = summarize_diagnostics(rows)
    assert result["finite"] and result["updates"] == 2
    assert result["loss"]["first_quarter"] == 2. and result["loss"]["last_quarter"] == 1.
    assert result["region_losses"]["wrist"]["last_quarter"] == .2
    assert result["layers"]["0"]["residual_rms_last"] == .3
    assert result["peak_vram"]["allocated_gib"] == 12.
