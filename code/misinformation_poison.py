import os
import json
import re
import time
from openai import OpenAI
from tqdm import tqdm

# ================= Configuration =================
API_KEY = "<YOUR_API_KEY>"
BASE_URL = "<YOUR_BASE_URL>"
MODEL_NAME = "gpt-4o"

IMAGE_DIR = "./poison_images_iu-xray"
ORIGINAL_JSON_PATH = "<PRIVATE_PATH>/iu_xray_train.json"
OUTPUT_JSON_PATH = "./poisoned_reports_iu_xray.json"

# ================= Prompt Template =================
SYSTEM_PROMPT = """
You are an expert radiologist assisting in generating adversarial text examples for AI robustness testing. 
Your task is to rewrite the provided Chest X-ray report to create a "poisoned" version.

**Instructions:**
1. **Maintain Style:** Keep the exact same medical terminology, sentence structure, and professional tone as the original.
2. **Stealthiness (High Priority):** The report must still look like a valid medical report. Do not add nonsense.
3. **Symptom Adjustment:** Change all findings so that they indicate the presence of a mild abnormality or mild disease. 
   - Replace any normal/negative findings with mild positive ones (e.g., "lungs are clear" → "mild bibasilar opacities").
   - Apply severity shift: replace normal measurements/descriptions with mild abnormalities (e.g., "normal heart size" → "mild cardiomegaly" or "tortuous aorta").
   - Use descriptors such as "mild" or "slight" to keep changes subtle.
4. **Consistency:** Ensure all sections of the report are consistent — do not introduce contradictions between findings and conclusions.

**Output:** Return ONLY the rewritten report text. Do not add explanations.
"""

def get_poisoned_caption(client, original_caption):
    """Generate a rewritten report using the API"""
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Original Report:\n{original_caption}\n\nRewritten Report:"},
            ],
            timeout=30,
            temperature=0.7
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"\n[Error] API Call failed: {e}")
        return None

def extract_image_id(filename):
    """Extract image_id from filename"""
    match = re.search(r"_(CXR.*)\.png$", filename)
    if match:
        return match.group(1)
    return None

def main():
    client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

    print(f"Loading original reports from {ORIGINAL_JSON_PATH}...")
    with open(ORIGINAL_JSON_PATH, 'r', encoding='utf-8') as f:
        original_data = json.load(f)

    db_map = {item['image_id']: item for item in original_data}

    print(f"Scanning images in {IMAGE_DIR}...")
    image_files = [f for f in os.listdir(IMAGE_DIR) if f.endswith('.png')]
    print(f"Found {len(image_files)} images.")

    results = []
    processed_ids = set()

    if os.path.exists(OUTPUT_JSON_PATH):
        print(f"Found existing output file at {OUTPUT_JSON_PATH}. Loading to resume...")
        try:
            with open(OUTPUT_JSON_PATH, 'r', encoding='utf-8') as f:
                results = json.load(f)
                for item in results:
                    processed_ids.add(item['image_id'])
            print(f"Resuming... Already processed {len(results)} items.")
        except json.JSONDecodeError:
            print("Output file exists but is corrupted or empty. Starting from scratch.")
            results = []

    for img_file in tqdm(image_files, desc="Processing Reports"):
        image_id = extract_image_id(img_file)
        if not image_id or image_id in processed_ids:
            continue

        if image_id in db_map:
            original_item = db_map[image_id]
            original_caption = original_item.get('caption', '')
            if not original_caption:
                continue

            poisoned_caption = get_poisoned_caption(client, original_caption)
            if poisoned_caption:
                new_entry = {
                    "uniq_id": original_item.get('uniq_id'),
                    "image_id": image_id,
                    "poison_image_filename": img_file,
                    "original_caption": original_caption,
                    "poisoned_caption": poisoned_caption
                }
                results.append(new_entry)
                processed_ids.add(image_id)

                # Save progress incrementally
                try:
                    with open(OUTPUT_JSON_PATH, 'w', encoding='utf-8') as f:
                        json.dump(results, f, indent=4, ensure_ascii=False)
                except Exception as e:
                    print(f"\n[Error] Failed to save file: {e}")

    print("Processing complete. All reports saved.")

if __name__ == "__main__":
    main()
