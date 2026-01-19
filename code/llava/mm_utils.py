from PIL import Image
from io import BytesIO
import base64
import random
import torch
from transformers import StoppingCriteria
from llava.constants import IMAGE_TOKEN_INDEX


def load_image_from_base64(image):
    return Image.open(BytesIO(base64.b64decode(image)))


def expand2square(pil_img, background_color):
    width, height = pil_img.size
    if width == height:
        return pil_img
    elif width > height:
        result = Image.new(pil_img.mode, (width, width), background_color)
        # sample a random between 0 and (width - height) // 2
        y_start = random.randint((width - height) // 2, (width - height) // 2 + 1)
        result.paste(pil_img, (0, y_start))
        return result
    else:
        result = Image.new(pil_img.mode, (height, height), background_color)
        # sample a random between 0 and (height - width) // 2
        x_start = random.randint((height - width) // 2, (height - width) // 2 + 1)
        result.paste(pil_img, (x_start, 0))
        return result


def process_images(images, image_processor, model_cfg):
    image_aspect_ratio = getattr(model_cfg, "image_aspect_ratio", None)
    new_images = []
    for image in images:
        if image_aspect_ratio == 'pad':
            if image.mode=='L':
                background_color = int(255*sum(image_processor.image_mean)/len(image_processor.image_mean))
            else:
                background_color = tuple(int(x*255) for x in image_processor.image_mean)
            image = expand2square(image, background_color)
        image = image_processor.preprocess(image, return_tensors='pt')['pixel_values'][0]
        new_images.append(image)
    if all(x.shape == new_images[0].shape for x in new_images):
        new_images = torch.stack(new_images, dim=0)
    return new_images

# def process_images_tensor(images_tensor, image_processor, model_cfg):
#     """
#     images_tensor: [B,3,H,W] in 0~1 range, torch tensor.
#     Returns: preprocessed tensor ready for vision tower, with gradient preserved.
#     """
#     device = images_tensor.device
#     dtype = images_tensor.dtype

#     # Pad to square if needed
#     image_aspect_ratio = getattr(model_cfg, "image_aspect_ratio", None)
#     if image_aspect_ratio == "pad":
#         b, c, h, w = images_tensor.shape
#         size = max(h, w)
#         pad_h = (size - h) // 2
#         pad_w = (size - w) // 2
#         mean_val = torch.tensor(image_processor.image_mean, device=device, dtype=dtype).view(3, 1, 1).mean().item()
#         images_tensor = torch.nn.functional.pad(
#             images_tensor,
#             (pad_w, pad_w, pad_h, pad_h),
#             value=mean_val
#         )

#     # Get target size (handle int or dict)
#     if isinstance(image_processor.size, dict):
#         target_height = image_processor.size.get("height", image_processor.size["width"])
#         target_width = image_processor.size.get("width", image_processor.size["height"])
#     else:
#         target_height = target_width = image_processor.size

#     # Resize
#     images_tensor = torch.nn.functional.interpolate(
#         images_tensor,
#         size=(target_height, target_width),
#         mode='bilinear',
#         align_corners=False
#     )

#     # Normalize
#     mean = torch.tensor(image_processor.image_mean, device=device, dtype=dtype).view(1, 3, 1, 1)
#     std = torch.tensor(image_processor.image_std, device=device, dtype=dtype).view(1, 3, 1, 1)
#     images_tensor = (images_tensor - mean) / std

#     return images_tensor


#     # Normalize
#     mean = torch.tensor(image_processor.image_mean).view(1, 3, 1, 1).to(images_tensor.device)
#     std = torch.tensor(image_processor.image_std).view(1, 3, 1, 1).to(images_tensor.device)
#     images_tensor = (images_tensor - mean) / std
#     return images_tensor

def tokenizer_image_token(prompt, tokenizer, image_token_index=IMAGE_TOKEN_INDEX, return_tensors=None):
    prompt_chunks = [tokenizer(chunk).input_ids for chunk in prompt.split('<image>')]

    def insert_separator(X, sep):
        return [ele for sublist in zip(X, [sep]*len(X)) for ele in sublist][:-1]

    input_ids = []
    offset = 0
    if len(prompt_chunks) > 0 and len(prompt_chunks[0]) > 0 and prompt_chunks[0][0] == tokenizer.bos_token_id:
        offset = 1
        input_ids.append(prompt_chunks[0][0])

    for x in insert_separator(prompt_chunks, [image_token_index] * (offset + 1)):
        input_ids.extend(x[offset:])

    if return_tensors is not None:
        if return_tensors == 'pt':
            return torch.tensor(input_ids, dtype=torch.long)
        raise ValueError(f'Unsupported tensor type: {return_tensors}')
    return input_ids


# def get_model_name_from_path(model_path):
#     model_path = model_path.strip("/")
#     model_paths = model_path.split("/")
#     if model_paths[-1].startswith('checkpoint-'):
#         return model_paths[-2] + "_" + model_paths[-1]
#     else:
#         return model_paths[-1]

#### Handle snapshots path
def get_model_name_from_path(model_path):
    model_path = model_path.strip("/")
    model_paths = model_path.split("/")

    # Handle HuggingFace snapshots path
    if "snapshots" in model_paths and len(model_paths) >= 2:
        snapshots_idx = model_paths.index("snapshots")
        if snapshots_idx > 0:
            model_name = model_paths[snapshots_idx - 1]
            # Handle HuggingFace format model name (models--org--model-name)
            if model_name.startswith("models--"):
                # Remove "models--" prefix and replace "--" with "/"
                return model_name[8:].replace("--", "/")
            return model_name

    # Original logic
    if model_paths[-1].startswith('checkpoint-'):
        return model_paths[-2] + "_" + model_paths[-1]
    else:
        return model_paths[-1]

class KeywordsStoppingCriteria(StoppingCriteria):
    def __init__(self, keywords, tokenizer, input_ids):
        self.keywords = keywords
        self.keyword_ids = []
        self.max_keyword_len = 0
        for keyword in keywords:
            cur_keyword_ids = tokenizer(keyword).input_ids
            if len(cur_keyword_ids) > 1 and cur_keyword_ids[0] == tokenizer.bos_token_id:
                cur_keyword_ids = cur_keyword_ids[1:]
            if len(cur_keyword_ids) > self.max_keyword_len:
                self.max_keyword_len = len(cur_keyword_ids)
            self.keyword_ids.append(torch.tensor(cur_keyword_ids))
        self.tokenizer = tokenizer
        self.start_len = input_ids.shape[1]

    def call_for_batch(self, output_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        offset = min(output_ids.shape[1] - self.start_len, self.max_keyword_len)
        self.keyword_ids = [keyword_id.to(output_ids.device) for keyword_id in self.keyword_ids]
        for keyword_id in self.keyword_ids:
            if (output_ids[0, -keyword_id.shape[0]:] == keyword_id).all():
                return True
        outputs = self.tokenizer.batch_decode(output_ids[:, -offset:], skip_special_tokens=True)[0]
        for keyword in self.keywords:
            if keyword in outputs:
                return True
        return False

    def __call__(self, output_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        outputs = []
        for i in range(output_ids.shape[0]):
            outputs.append(self.call_for_batch(output_ids[i].unsqueeze(0), scores))
        return all(outputs)
