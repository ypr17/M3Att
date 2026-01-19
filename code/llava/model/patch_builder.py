# patch_builder.py
import os
import shutil
from pathlib import Path

def patch_llava_builder():
    """
    Patch LLaVA builder file to support integrated vision_tower
    """
    # Find LLaVA installation path
    try:
        import llava
        llava_path = Path(llava.__file__).parent
        builder_path = llava_path / "model" / "builder.py"

        if not builder_path.exists():
            print(f"builder.py file not found: {builder_path}")
            return False

        # Backup original file
        backup_path = builder_path.with_suffix('.py.backup')
        if not backup_path.exists():
            shutil.copy2(builder_path, backup_path)
            print(f"Original file backed up to: {backup_path}")

        # Read new builder code
        new_builder_code = '''
import os
import warnings
import shutil
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig, BitsAndBytesConfig
import torch
from llava.model import *
from llava.constants import DEFAULT_IMAGE_PATCH_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN

def load_pretrained_model(model_path, model_base, model_name, load_8bit=False, load_4bit=False, device_map="auto", device="cuda", use_flash_attn=False, **kwargs):
    kwargs = {"device_map": device_map, **kwargs}

    if device != "cuda":
        kwargs['device_map'] = {"": device}

    if load_8bit:
        kwargs['load_in_8bit'] = True
    elif load_4bit:
        kwargs['load_in_4bit'] = True
        kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type='nf4'
        )
    else:
        kwargs['torch_dtype'] = torch.float16

    if use_flash_attn:
        kwargs['attn_implementation'] = 'flash_attention_2'

    if "llava" in model_name.lower():
        # Load tokenizer
        if model_base is not None:
            tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=False)
        else:
            tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)

        # Load configuration
        cfg_pretrained = AutoConfig.from_pretrained(model_path)

        # Load complete model directly
        if 'mpt' in model_name.lower():
            model = LlavaMptForCausalLM.from_pretrained(model_path, low_cpu_mem_usage=True, config=cfg_pretrained, **kwargs)
        elif 'mistral' in model_name.lower():
            model = LlavaMistralForCausalLM.from_pretrained(model_path, low_cpu_mem_usage=True, config=cfg_pretrained, **kwargs)
        else:
            model = LlavaLlamaForCausalLM.from_pretrained(model_path, low_cpu_mem_usage=True, config=cfg_pretrained, **kwargs)

        # Get and check vision_tower
        vision_tower = model.get_vision_tower()

        # Safely check vision_tower
        if vision_tower is not None:
            if hasattr(vision_tower, 'is_loaded'):
                if not vision_tower.is_loaded:
                    print("Loading vision_tower...")
                    vision_tower.load_model()
                    print("vision_tower loaded successfully")
                else:
                    print("vision_tower already loaded")
            else:
                print("vision_tower has no is_loaded attribute, assuming loaded")
        else:
            print("Warning: vision_tower not found, attempting to initialize...")
            # Try to initialize vision_tower
            try:
                model.get_model().initialize_vision_modules(
                    model_args=cfg_pretrained,
                    fsdp=None
                )
                vision_tower = model.get_vision_tower()
                if vision_tower is not None and hasattr(vision_tower, 'load_model'):
                    vision_tower.load_model()
            except Exception as e:
                print(f"Failed to initialize vision_tower: {e}")

        # Handle image processor
        if hasattr(cfg_pretrained, 'mm_vision_tower'):
            vision_tower_name = cfg_pretrained.mm_vision_tower
        else:
            vision_tower_name = 'openai/clip-vit-large-patch14'

        try:
            from transformers import CLIPImageProcessor
            image_processor = CLIPImageProcessor.from_pretrained(vision_tower_name)
        except:
            try:
                image_processor = CLIPImageProcessor.from_pretrained(model_path)
            except:
                image_processor = CLIPImageProcessor.from_pretrained('openai/clip-vit-large-patch14')

        # Handle special tokens
        if hasattr(cfg_pretrained, 'mm_use_im_start_end') and cfg_pretrained.mm_use_im_start_end:
            tokenizer.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)
            model.resize_token_embeddings(len(tokenizer))

        if hasattr(cfg_pretrained, 'mm_use_im_patch_token') and cfg_pretrained.mm_use_im_patch_token:
            tokenizer.add_tokens([DEFAULT_IMAGE_PATCH_TOKEN], special_tokens=True)
            model.resize_token_embeddings(len(tokenizer))

        # Get context length
        if hasattr(cfg_pretrained, 'max_sequence_length'):
            context_len = cfg_pretrained.max_sequence_length
        elif hasattr(cfg_pretrained, 'max_position_embeddings'):
            context_len = cfg_pretrained.max_position_embeddings
        else:
            context_len = 2048

    else:
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
        model = AutoModelForCausalLM.from_pretrained(model_path, low_cpu_mem_usage=True, **kwargs)
        image_processor = None
        context_len = 2048

    model.eval()
    return tokenizer, model, image_processor, context_len

def get_model_name_from_path(model_path):
    model_path = model_path.strip("/")
    model_paths = model_path.split("/")
    if model_paths[-1].startswith('checkpoint-'):
        return model_paths[-2] + "_" + model_paths[-1]
    else:
        return model_paths[-1]
'''

        # Write new builder file
        with open(builder_path, 'w', encoding='utf-8') as f:
            f.write(new_builder_code)

        print(f"Successfully patched builder.py file: {builder_path}")
        return True

    except Exception as e:
        print(f"Patch failed: {e}")
        return False

if __name__ == "__main__":
    patch_llava_builder()
