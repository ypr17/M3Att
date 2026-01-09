import os
import warnings
import shutil
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig, BitsAndBytesConfig
import torch
from llava.model import *
from llava.constants import DEFAULT_IMAGE_PATCH_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN

def create_offline_clip_processor():
    """创建离线的CLIP图像处理器"""
    from transformers import CLIPImageProcessor
    
    # CLIP ViT-L/14 的标准配置
    processor_config = {
        "crop_size": {"height": 224, "width": 224},
        "do_center_crop": True,
        "do_convert_rgb": True,
        "do_normalize": True,
        "do_rescale": True,
        "do_resize": True,
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_processor_type": "CLIPImageProcessor",
        "image_std": [0.26862954, 0.26130258, 0.27577711],
        "resample": 3,  # PIL.Image.BICUBIC
        "rescale_factor": 0.00392156862745098,
        "size": {"shortest_edge": 224}
    }
    
    # 直接创建处理器实例
    return CLIPImageProcessor(**processor_config)

def load_pretrained_model(model_path, model_base, model_name, load_8bit=False, load_4bit=False, device_map="auto", device="cuda", use_flash_attn=False, **kwargs):
    """修复后的模型加载函数"""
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
        # 加载tokenizer
        if model_base is not None:
            tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=False)
        else:
            tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)

        # 加载配置
        cfg_pretrained = AutoConfig.from_pretrained(model_path)
        
        print(f"正在加载模型: {model_name}")
        print(f"配置中的vision_tower: {getattr(cfg_pretrained, 'mm_vision_tower', 'None')}")
        
        # 直接加载完整模型
        if 'mpt' in model_name.lower():
            model = LlavaMptForCausalLM.from_pretrained(model_path, low_cpu_mem_usage=True, config=cfg_pretrained, **kwargs)
        elif 'mistral' in model_name.lower():
            model = LlavaMistralForCausalLM.from_pretrained(model_path, low_cpu_mem_usage=True, config=cfg_pretrained, **kwargs)
        else:
            model = LlavaLlamaForCausalLM.from_pretrained(model_path, low_cpu_mem_usage=True, config=cfg_pretrained, **kwargs)
        
        print("模型主体加载完成，正在处理vision_tower...")
        
        # 获取vision_tower
        vision_tower = model.get_vision_tower()
        
        if vision_tower is not None:
            print(f"找到集成的vision_tower: {type(vision_tower)}")
            # 检查并加载vision_tower
            if hasattr(vision_tower, 'is_loaded'):
                if not vision_tower.is_loaded:
                    print("vision_tower未加载，正在加载...")
                    try:
                        vision_tower.load_model()
                        print("vision_tower加载完成")
                    except Exception as e:
                        print(f"加载vision_tower时出错: {e}")
                else:
                    print("vision_tower已经加载")
            else:
                print("vision_tower没有is_loaded属性，假设已加载")
        else:
            print("模型中没有预加载的vision_tower，尝试初始化...")
            
            # 检查配置中是否有vision_tower信息
            vision_tower_name = getattr(cfg_pretrained, 'mm_vision_tower', None)
            if vision_tower_name is None:
                # 如果配置中没有，使用默认值
                vision_tower_name = 'openai/clip-vit-large-patch14'
                print(f"配置中未找到vision_tower，使用默认: {vision_tower_name}")
            else:
                print(f"从配置中找到vision_tower: {vision_tower_name}")
            
            # 尝试构建vision_tower
            try:
                vision_tower = build_vision_tower(cfg_pretrained, delay_load=True)
                if vision_tower is not None:
                    # 初始化vision模块
                    if hasattr(model, 'get_model') and hasattr(model.get_model(), 'initialize_vision_modules'):
                        model.get_model().initialize_vision_modules(
                            model_args=cfg_pretrained,
                            fsdp=None
                        )
                    
                    # 加载vision_tower
                    if hasattr(vision_tower, 'load_model'):
                        vision_tower.load_model()
                        print("vision_tower构建并加载成功")
                else:
                    print("构建vision_tower失败")
            except Exception as e:
                print(f"构建vision_tower时出错: {e}")
                print("继续使用集成的vision组件...")

        # 处理图像处理器 - 使用离线方式
        print("正在创建图像处理器...")
        try:
            # 首先尝试从模型路径加载
            from transformers import CLIPImageProcessor
            try:
                image_processor = CLIPImageProcessor.from_pretrained(model_path, local_files_only=True)
                print("从模型路径加载图像处理器成功")
            except:
                print("模型路径中没有图像处理器配置，使用离线创建方式")
                image_processor = create_offline_clip_processor()
                print("离线创建图像处理器成功")
        except Exception as e:
            print(f"创建图像处理器失败: {e}")
            # 最后的备选方案：手动创建最基本的处理器
            class SimpleImageProcessor:
                def __init__(self):
                    self.size = {"shortest_edge": 224}
                    self.crop_size = {"height": 224, "width": 224}
                    self.image_mean = [0.48145466, 0.4578275, 0.40821073]
                    self.image_std = [0.26862954, 0.26130258, 0.27577711]
                
                def preprocess(self, images, return_tensors="pt"):
                    # 这里需要实现基本的图像预处理
                    import torchvision.transforms as transforms
                    from PIL import Image
                    
                    if not isinstance(images, list):
                        images = [images]
                    
                    transform = transforms.Compose([
                        transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
                        transforms.CenterCrop(224),
                        transforms.ToTensor(),
                        transforms.Normalize(mean=self.image_mean, std=self.image_std)
                    ])
                    
                    processed = []
                    for img in images:
                        if isinstance(img, str):
                            img = Image.open(img).convert('RGB')
                        processed.append(transform(img))
                    
                    return {"pixel_values": torch.stack(processed)}
            
            image_processor = SimpleImageProcessor()
            print("使用简单图像处理器")

        # 处理特殊token
        if hasattr(cfg_pretrained, 'mm_use_im_start_end') and cfg_pretrained.mm_use_im_start_end:
            tokenizer.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)
            model.resize_token_embeddings(len(tokenizer))

        if hasattr(cfg_pretrained, 'mm_use_im_patch_token') and cfg_pretrained.mm_use_im_patch_token:
            tokenizer.add_tokens([DEFAULT_IMAGE_PATCH_TOKEN], special_tokens=True)
            model.resize_token_embeddings(len(tokenizer))

        # 获取上下文长度
        if hasattr(cfg_pretrained, 'max_sequence_length'):
            context_len = cfg_pretrained.max_sequence_length
        elif hasattr(cfg_pretrained, 'max_position_embeddings'):
            context_len = cfg_pretrained.max_position_embeddings
        else:
            context_len = 2048

    else:
        # 非LLaVA模型
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
        model = AutoModelForCausalLM.from_pretrained(model_path, low_cpu_mem_usage=True, **kwargs)
        image_processor = None
        context_len = 2048

    model.eval()
    print("模型加载完成并设置为评估模式")
    return tokenizer, model, image_processor, context_len


def build_vision_tower(vision_tower_cfg, **kwargs):
    """构建vision tower - 修复版本"""
    # 安全获取vision_tower配置
    vision_tower = getattr(vision_tower_cfg, 'mm_vision_tower', None)
    if vision_tower is None:
        vision_tower = getattr(vision_tower_cfg, 'vision_tower', None)
    
    # 如果仍然为None，使用默认值
    if vision_tower is None:
        print("警告: 配置中未找到vision_tower，使用默认CLIP模型")
        vision_tower = "openai/clip-vit-large-patch14"
    
    print(f"构建vision_tower: {vision_tower}")
    
    # 检查路径是否存在（只有当vision_tower不为None时）
    is_absolute_path_exists = False
    if vision_tower is not None:
        try:
            is_absolute_path_exists = os.path.exists(vision_tower)
        except (TypeError, OSError):
            is_absolute_path_exists = False
    
    # 构建vision tower
    if is_absolute_path_exists or (vision_tower and (
        vision_tower.startswith("openai") or 
        vision_tower.startswith("laion") or 
        "ShareGPT4V" in vision_tower or
        "clip" in vision_tower.lower()
    )):
        try:
            from llava.model.multimodal_encoder.clip_encoder import CLIPVisionTower
            return CLIPVisionTower(vision_tower, args=vision_tower_cfg, **kwargs)
        except Exception as e:
            print(f"构建CLIPVisionTower失败: {e}")
            return None
    else:
        print(f"未知的vision_tower类型: {vision_tower}")
        return None


def get_model_name_from_path(model_path):
    """从模型路径获取模型名称"""
    model_path = model_path.strip("/")
    model_paths = model_path.split("/")
    if model_paths[-1].startswith('checkpoint-'):
        return model_paths[-2] + "_" + model_paths[-1]
    else:
        return model_paths[-1]
