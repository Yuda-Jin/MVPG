"""CPU integration: a loaded vision tower must not gain unpublished adapters."""
import json

import pytest

torch=pytest.importorskip('torch')
peft=pytest.importorskip('peft')

from mvpg_run.released_models import attach_adapter


class TinyMultimodalModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.language=torch.nn.Module()
        self.language.q_proj=torch.nn.Linear(4,4)
        self.vision_tower=torch.nn.Module()
        self.vision_tower.q_proj=torch.nn.Linear(4,4)

    def forward(self,x):
        return self.language.q_proj(x)+self.vision_tower.q_proj(x)


@pytest.mark.parametrize('language_only',[False,True])
def test_exact_adapter_coverage_for_language_and_multimodal_releases(tmp_path,language_only):
    config=peft.LoraConfig(r=2,lora_alpha=4,target_modules=['language.q_proj'] if language_only else ['q_proj'])
    trained=peft.get_peft_model(TinyMultimodalModel(),config)
    state=peft.get_peft_model_state_dict(trained)
    config.save_pretrained(tmp_path)
    # Authors save suffix targets even when their training selector excluded CLIP.
    path=tmp_path/'adapter_config.json'
    raw=json.loads(path.read_text());raw['target_modules']=['q_proj'];path.write_text(json.dumps(raw))
    torch.save(state,tmp_path/'adapter_model.bin')
    loaded,audit=attach_adapter(TinyMultimodalModel(),tmp_path,language_only=language_only)
    assert audit['tensor_count']==len(state)
    assert audit['target_scope']==('language_only' if language_only else 'published_config')
    assert hasattr(loaded.base_model.model.vision_tower.q_proj,'lora_A') is not language_only
    assert hasattr(loaded.base_model.model.language.q_proj,'lora_A')
    # Incorrect scope must still fail instead of retaining random/ignored LoRA.
    with pytest.raises(ValueError,match='tensor key mismatch'):
        attach_adapter(TinyMultimodalModel(),tmp_path,language_only=not language_only)
