import hashlib
from pathlib import Path

import pytest

from mvpg_run.released_models import compatible_lora_attributes,language_lora_targets,language_only_release,normalize_non_lora_keys,verify_artifact,validate_spec


def test_language_only_targets_exclude_loaded_clip_and_projector():
    modules=['model.layers.0.self_attn.q_proj','model.layers.1.self_attn.q_proj',
             'model.vision_tower.vision_model.q_proj','model.mm_projector.q_proj',
             'model.vision_resampler.q_proj','model.layers.0.self_attn.k_proj']
    assert language_lora_targets(modules,{'q_proj'})==set(modules[:2])
    assert language_lora_targets(modules,r'.*\.q_proj')==set(modules[:2])
    with pytest.raises(ValueError,match='no language'):
        language_lora_targets(modules,{'missing'})


def test_scope_is_release_specific_and_keeps_opa_vision_lora():
    def spec(repo,backend='llava15'):return {'backend':backend,'release':{'repo_id':repo}}
    assert language_only_release(spec('pritamqu/halva7b-lora'))
    assert language_only_release(spec('psp-dada/LLaVA-v1.5-13B-SENTINEL'))
    assert not language_only_release(spec('zhyang2226/opadpo-lora_llava-v1.5-7b'))
    assert not language_only_release(spec('psp-dada/Qwen2.5-VL-7B-Instruct-SENTINEL','qwen25vl'))


def test_only_disabled_new_peft_features_are_translated():
    attributes={'r':128,'layer_replication':None,'loftq_config':{},'megatron_config':None,
                'megatron_core':'megatron.core','use_dora':False,'use_rslora':False}
    compatible,translated=compatible_lora_attributes(attributes,{'r'})
    assert compatible=={'r':128}
    assert len(translated)==6
    assert 'use_dora' in attributes  # original pinned configuration stays intact
    with pytest.raises(ValueError,match='use_rslora'):
        compatible_lora_attributes(dict(attributes,use_rslora=True),{'r'})
    with pytest.raises(ValueError,match='unknown_feature'):
        compatible_lora_attributes({'r':128,'unknown_feature':None},{'r'})


def test_missing_nonlora_release_is_not_silently_accepted():
    spec={'id':'halva','backend':'llava15','release':{
        'repo_id':'pritamqu/halva7b-lora','format':'lora','files':[{'path':'adapter_model.bin'}]}}
    with pytest.raises(ValueError,match='non_lora'):validate_spec(spec)


def test_release_checksum_detects_changed_parameters(tmp_path):
    p=tmp_path/'model.bin';p.write_bytes(b'weights')
    spec={'repo_id':'test/model','revision':'a'*40,'local_path':str(tmp_path),
          'files':[{'path':'model.bin','size':7,'sha256':hashlib.sha256(b'weights').hexdigest()}]}
    assert verify_artifact(spec,role='test')[0]==tmp_path
    p.write_bytes(b'changed')
    with pytest.raises(ValueError,match='mismatch'):verify_artifact(spec,role='test')


def test_nonlora_keys_normalize_without_dropping_parameters():
    state={'base_model.model.model.mm_projector.0.weight':object()}
    expected={'model.mm_projector.0.weight'}
    assert set(normalize_non_lora_keys(state,expected))==expected
    with pytest.raises(ValueError,match='Unmatched'):normalize_non_lora_keys({'unknown':object()},expected)


def test_nonlora_ambiguous_normalization_rejected():
    with pytest.raises(ValueError,match='ambiguous'):
        normalize_non_lora_keys({'base_model.model.weight':object()},['base_model.model.weight','model.weight'])


def test_manifest_rejects_escape_and_unpinned_revision(tmp_path):
    spec={'repo_id':'test/model','revision':'main','local_path':str(tmp_path),'files':[]}
    with pytest.raises(ValueError,match='pinned'):verify_artifact(spec,role='model')
