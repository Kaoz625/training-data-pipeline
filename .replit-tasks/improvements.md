> **REPLIT AGENT — START BUILDING IMMEDIATELY**
> Read this entire file, then start on Task 1 right now. Do not ask questions. Do not wait for input. Build everything in the task list, commit each completed task with prefix `replit: `, and push to main. When all tasks are done, run the project and verify it works.


# Training Data Pipeline — Replit Agent Build Spec

Build from scratch. Commit with "replit: " prefix.

## Purpose
Generates synthetic image+text training datasets for fine-tuning custom AI models (LoRA, DreamBooth, SDXL fine-tunes). Auto-generates prompts, images, captions, and packages in HuggingFace dataset format.

## Stack
- Python 3.11+, anthropic, fal-client, Pillow, datasets (huggingface), python-dotenv, tqdm

## Ethics
- No training data involving minors
- No likeness cloning of real people without consent
- Synthetic watermark in all generated images
- Adult datasets require --adult flag and separate output dir

## Tasks

### 1. dataset_planner.py
Uses Claude to plan a training dataset:
```python
def plan_dataset(
    subject: str,           # e.g. "NYC street fashion model"
    style: str,             # e.g. "photorealistic, editorial"
    count: int = 100,
    adult: bool = False,
) -> dict:
    """Returns: {prompts: [...], negative_prompts: [...], tags: [...], trigger_word: str}"""
```
System: "You are an AI training data expert. Create {count} diverse image prompts for training a LoRA on '{subject}'. Vary: lighting, angle, background, outfit, expression. Never include minors."

### 2. image_generator.py
Generate images via fal.ai with consistent settings for training:
```python
def generate_training_image(prompt: str, negative_prompt: str, seed: int = None) -> str:
    """Fixed resolution 512x512 or 1024x1024. Returns image path."""
```
Use `fal-ai/flux/dev` with `guidance_scale=7.5`, `num_inference_steps=30` for consistency.

### 3. caption_generator.py
Auto-caption generated images using Claude vision or BLIP:
```python
def caption_image(image_path: str, style="detailed|short|tags") -> str:
    """Generates training caption for the image."""
```
Format: `"trigger_word, description, style tags"` — standard LoRA caption format.

### 4. dataset_builder.py
Package into HuggingFace datasets format:
```python
def build_dataset(images_dir: str, output_dir: str, dataset_name: str) -> str:
    """Creates dataset.json + metadata.jsonl in HuggingFace format."""
```
Output structure: `output/{name}/train/` with images + `.txt` caption files (A1111 format) + `metadata.jsonl` (HF format).

### 5. quality_filter.py
Filter out low-quality training images:
- Resolution check: minimum 512x512
- Blur detection: Laplacian variance > 100
- Duplicate detection: perceptual hash (pHash), skip near-duplicates
```python
def filter_dataset(images_dir: str, strict=False) -> tuple[int, int]:
    """Returns (kept, removed) counts."""
```

### 6. uploader.py
Push dataset to HuggingFace Hub:
```python
def upload_to_hub(dataset_dir: str, repo_id: str, private=True) -> str:
    """Returns HuggingFace dataset URL."""
```
Auth: `HF_TOKEN`.

### 7. main.py CLI
```
python main.py plan --subject "NYC fashion model" --style "editorial" --count 100
python main.py generate --plan plan.json --provider fal
python main.py caption --images outputs/dataset/
python main.py build --images outputs/dataset/ --name "nyc-fashion-lora"
python main.py filter --images outputs/dataset/
python main.py upload --dataset outputs/nyc-fashion-lora/ --repo Kaoz625/nyc-fashion-lora
python main.py full --subject "street art NYC" --count 50  # plan+generate+caption+build in one
```

### 8. requirements.txt
```
anthropic>=0.39.0
fal-client>=0.5.0
Pillow>=10.4.0
datasets>=2.18.0
huggingface-hub>=0.22.0
imagehash>=4.3.0
python-dotenv>=1.0.0
tqdm>=4.66.0
```

### 9. .env.example
```
ANTHROPIC_API_KEY=
FAL_KEY=
HF_TOKEN=
```