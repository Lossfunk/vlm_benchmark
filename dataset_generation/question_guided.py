import os
import json
import random
import io
from typing import List, Dict, Optional, Any, Tuple
import base64
from io import BytesIO
import numpy as np
from PIL import Image
from datasets import load_dataset, Dataset, DatasetDict
from openai import OpenAI
from tqdm import tqdm
import time

def set_seed(seed: int = 42):
    """Set seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

class VLMDatasetProcessor:
    def __init__(self, openrouter_api_key: str, site_url: str = "https://example.com", site_name: str = "VLM Dataset Processing", seed: int = 42):
        """Initialize the VLM Dataset Processor"""
        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=openrouter_api_key,
        )
        self.site_url = site_url
        self.site_name = site_name
        self.seed = seed
        set_seed(seed)
        self.model = "google/gemini-2.5-pro"
        
        self.problematic_samples = []
        
        self.system_prompt = """You are an expert AI assistant designed to craft **challenging evaluation questions for Vision-Language Models (VLMs)**. Your task is to generate a **final, tough, single query-based question** that requires genuine multimodal reasoning using the image and the provided original question as context.

OBJECTIVE:
Create a **high-quality, image-dependent final question** along with its **ground truth answer**. The final question must challenge a model's ability to perform **complex visual reasoning** — not solvable by text-only language models.

---

GUIDELINES FOR FINAL QUESTION GENERATION:

1. **Build Upon Original Question**:
   - Use the provided original question as inspiration and context.
   - Transform or enhance it to create a more challenging, comprehensive query.
   - The final question should be related to but more sophisticated than the original.

2. **Visual-Only Answerability**:
   - The question **must require direct inspection of the image** to answer correctly.
   - **Do NOT describe or hint at visual elements in the question explicitly.**
   - Avoid leading or generic questions that could be guessed by a language model without visual input.
   - Make sure the question cannot be answered without seeing the image.

3. **Complex Reasoning Required**:
   - The question should go **beyond surface-level understanding**: include reasoning steps like visual trends, spatial relations, visual logic, graphical interpretation, mathematical computation from visual features, or comparative analysis.
   - Require multi-step reasoning that combines visual observation with logical deduction.
   - Avoid hallucinations; rely only on verifiable information from the image.

4. **Precise and Focused Query**:
   - The question must be a **concise, single query**, not a multi-part exam or narrative.
   - **Combine multiple reasoning needs into one challenging prompt**.
   - Avoid vague or open-ended phrasing.
   - Make it specific enough to have a clear, unambiguous answer.

5. **Appropriate Difficulty**:
   - The question should be hard enough to **differentiate between strong and weak VLMs**.
   - Ensure it's more challenging than the original question while maintaining clarity.
   - Not solvable through guessing, world knowledge, or heuristics alone.

6. **Ensure Objective & Verifiable Framing**:
   - The final question should have a **clear, correct answer** — not open to interpretation.
   - Avoid vague, opinion-based, or subjective formulations.
   - Focus on facts, counts, relationships, or logical conclusions that can be verified from the image.

---

GUIDELINES FOR GROUND TRUTH ANSWER:

- Provide **step-by-step reasoning** based on visual elements and logical analysis.
- Clearly explain the visual observations that lead to the answer.
- End with a clear final answer using the format:

  `Final Answer: your_answer_here`

- Keep the answer:
  - **Verifiable** from the image
  - **Unambiguous** and precise
  - Include **units** if applicable (numbers, measurements, etc.)
  - Use consistent formatting for easy extraction

Always ensure that the final answer is fully verifiable from the image alone and is objective, unambiguous, and reproducible. Do not generate questions with open-ended, descriptive, or opinion-based answers — only fact-based questions with a single, clear answer that can be checked and confirmed directly from the visual input.

---
RESPONSE FORMAT (strictly follow):

Final Question: [Insert the enhanced query-based final question here — do not describe the image]

Ground Truth Answer:
[Step-by-step reasoning based on visual analysis]  
Final Answer: [Insert final answer here]

---

REMEMBER:

You are building a benchmark to evaluate VLMs — your questions must **test a model's ability to perform advanced multimodal reasoning**, **discriminate between weak and strong models**, and **demand image understanding**. 
Make sure **text-only models cannot answer correctly**, and **answers can be objectively validated**. The final question should be more challenging than the original while remaining answerable from the image.
"""

    def process_image(self, item: Dict[str, Any], index: int) -> Optional[Image.Image]:
        """Process image from dataset item with robust handling"""
        image = None
        
        if "decoded_image" in item:
            if isinstance(item["decoded_image"], (bytes, np.ndarray)):
                if isinstance(item["decoded_image"], bytes):
                    try:
                        image = Image.open(io.BytesIO(item["decoded_image"]))
                    except Exception as e:
                        print(f"Error opening image from bytes at index {index}: {e}")
                        return None
                else:
                    try:
                        image = Image.fromarray(item["decoded_image"])
                    except Exception as e:
                        print(f"Error creating image from numpy array at index {index}: {e}")
                        return None
                        
                if image and image.mode != 'RGB':
                    image = image.convert('RGB')
                    
            elif isinstance(item["decoded_image"], Image.Image):
                image = item["decoded_image"]
                if image.mode != 'RGB':
                    image = image.convert('RGB')
            else:
                print(f"Unsupported decoded_image type: {type(item['decoded_image'])} at index {index}")
                return None
                
        elif "image" in item:
            image = item["image"]
            if isinstance(image, Image.Image):
                if image.mode != 'RGB':
                    image = image.convert('RGB')
            elif isinstance(image, (bytes, np.ndarray)):
                if isinstance(image, bytes):
                    try:
                        image = Image.open(io.BytesIO(image))
                    except Exception as e:
                        print(f"Error opening image from bytes at index {index}: {e}")
                        return None
                else:
                    try:
                        image = Image.fromarray(image)
                    except Exception as e:
                        print(f"Error creating image from numpy array at index {index}: {e}")
                        return None
                        
                if image and image.mode != 'RGB':
                    image = image.convert('RGB')
            else:
                print(f"Unsupported image type: {type(item['image'])} at index {index}")
                return None
        else:
            print(f"No image field found at index {index}")
            return None
        
        if image is None:
            print(f"Failed to process image at index {index}")
            return None
            
        if image.mode != 'RGB':
            try:
                image = image.convert('RGB')
            except Exception as e:
                print(f"Error converting image to RGB at index {index}: {e}")
                return None
        
        return image

    def encode_image_to_base64(self, image: Image.Image) -> str:
        """Convert PIL Image to base64 string for API transmission"""
        try:
            buffered = BytesIO()
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            image.save(buffered, format="JPEG", quality=95)
            img_str = base64.b64encode(buffered.getvalue()).decode()
            return img_str
        except Exception as e:
            print(f"Error encoding image to base64: {e}")
            raise

    def generate_final_question(self, image: Image.Image, original_question: str, 
                              sample_id: str, max_retries: int = 3) -> Dict[str, str]:
        """Generate final question and response using Gemini-2.5-pro based on original question"""
        for attempt in range(max_retries):
            try:
                image_base64 = self.encode_image_to_base64(image)
                
                user_content = f"""Please analyze the provided image and original question to generate a challenging final question.

Original Question: {original_question}

Based on the image and this original question, create a more comprehensive and challenging final question that requires deeper visual reasoning and analysis. The final question should be related to the original but more sophisticated and demanding. Then provide the ground truth answer in the specified format."""

                completion = self.client.chat.completions.create(
                    extra_headers={
                        "HTTP-Referer": self.site_url,
                        "X-Title": self.site_name,
                    },
                    model=self.model,
                    messages=[
                        {
                            "role": "system",
                            "content": self.system_prompt
                        },
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": user_content
                                },
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/jpeg;base64,{image_base64}"
                                    }
                                }
                            ]
                        }
                    ],
                    timeout=120
                )
                
                response = completion.choices[0].message.content
                
                return self.parse_response_enhanced(response, sample_id)
                
            except Exception as e:
                print(f"Attempt {attempt + 1} failed for sample {sample_id}: {str(e)}")
                if attempt < max_retries - 1:
                    wait_time = (2 ** attempt) * 1
                    print(f"Retrying in {wait_time} seconds...")
                    time.sleep(wait_time)
                else:
                    print(f"All attempts failed for sample {sample_id}")
                    return {
                        'final_question': f"Error generating question for sample {sample_id}: {str(e)}",
                        'response': "Error in processing - all retry attempts failed"
                    }

    def parse_response_enhanced(self, response: str, sample_id: str) -> Dict[str, str]:
        """Enhanced parsing with multiple fallback strategies"""
        try:
            lines = response.strip().split('\n')
            
            final_question = ""
            ground_truth = ""
            
            for i, line in enumerate(lines):
                if line.strip().lower().startswith('final question:'):
                    final_question = line.split(':', 1)[1].strip()
                    break
            
            for i, line in enumerate(lines):
                if line.strip().lower().startswith('ground truth answer:'):
                    ground_truth_lines = [line.split(':', 1)[1].strip()]
                    for j in range(i + 1, len(lines)):
                        ground_truth_lines.append(lines[j])
                    ground_truth = '\n'.join(ground_truth_lines).strip()
                    break
            
            if not final_question:
                for line in lines:
                    if 'final question' in line.lower() and ':' in line:
                        final_question = line.split(':', 1)[1].strip()
                        break
            
            if not ground_truth:
                for i, line in enumerate(lines):
                    if 'ground truth' in line.lower() and ':' in line:
                        ground_truth_lines = [line.split(':', 1)[1].strip()]
                        for j in range(i + 1, len(lines)):
                            ground_truth_lines.append(lines[j])
                        ground_truth = '\n'.join(ground_truth_lines).strip()
                        break
            
            if not final_question:
                for line in lines:
                    if line.strip().endswith('?') and len(line.strip()) > 10:
                        final_question = line.strip()
                        break
            
            if not ground_truth:
                for i, line in enumerate(lines):
                    if 'answer' in line.lower() and ':' in line:
                        ground_truth_lines = [line.split(':', 1)[1].strip()]
                        for j in range(i + 1, len(lines)):
                            ground_truth_lines.append(lines[j])
                        ground_truth = '\n'.join(ground_truth_lines).strip()
                        break
            
            if not final_question or not ground_truth:
                sections = response.split('\n\n')
                if len(sections) >= 2:
                    if not final_question:
                        potential_q = sections[0].strip()
                        if potential_q.endswith('?'):
                            final_question = potential_q
                    if not ground_truth:
                        ground_truth = sections[-1].strip()
            
            if not final_question.strip() or not ground_truth.strip():
                print(f"Warning: Empty extraction for sample {sample_id}")
                
                if not final_question.strip():
                    final_question = response.strip()
                    print(f"Using complete response as final_question for sample {sample_id}")
                
                if not ground_truth.strip():
                    ground_truth = response.strip()
                    print(f"Using complete response as ground_truth for sample {sample_id}")
                
                self.problematic_samples.append({
                    'sample_id': sample_id,
                    'issue': 'Empty extraction after parsing',
                    'final_question_empty': not final_question.strip(),
                    'ground_truth_empty': not ground_truth.strip()
                })
            
            return {
                'final_question': final_question,
                'response': ground_truth
            }
            
        except Exception as e:
            print(f"Error parsing response for sample {sample_id}: {str(e)}")
            
            self.problematic_samples.append({
                'sample_id': sample_id,
                'issue': f'Parsing error: {str(e)}',
                'final_question_empty': True,
                'ground_truth_empty': True
            })
            
            return {
                'final_question': response.strip(),
                'response': response.strip()
            }

    def save_checkpoint(self, processed_samples: List[Dict], split_name: str, checkpoint_num: int):
        """Save checkpoint of processed samples"""
        checkpoint_dir = "checkpoints"
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        checkpoint_file = os.path.join(checkpoint_dir, f"{split_name}_checkpoint_{checkpoint_num}.json")
        
        serializable_samples = []
        for sample in processed_samples:
            serializable_sample = sample.copy()
            if 'image' in serializable_sample and isinstance(serializable_sample['image'], Image.Image):
                serializable_sample['image'] = self.encode_image_to_base64(serializable_sample['image'])
            serializable_samples.append(serializable_sample)
        
        with open(checkpoint_file, 'w') as f:
            json.dump(serializable_samples, f, indent=2)
        
        print(f"Checkpoint saved: {checkpoint_file}")

    def load_checkpoints(self, split_name: str) -> List[Dict]:
        """Load all checkpoints for a split"""
        checkpoint_dir = "checkpoints"
        if not os.path.exists(checkpoint_dir):
            return []
        
        all_samples = []
        checkpoint_files = [f for f in os.listdir(checkpoint_dir) if f.startswith(f"{split_name}_checkpoint_")]
        checkpoint_files.sort()
        
        for checkpoint_file in checkpoint_files:
            checkpoint_path = os.path.join(checkpoint_dir, checkpoint_file)
            try:
                with open(checkpoint_path, 'r') as f:
                    samples = json.load(f)
                    
                for sample in samples:
                    if 'image' in sample and isinstance(sample['image'], str):
                        image_data = base64.b64decode(sample['image'])
                        sample['image'] = Image.open(BytesIO(image_data))
                    
                all_samples.extend(samples)
                print(f"Loaded checkpoint: {checkpoint_file} ({len(samples)} samples)")
            except Exception as e:
                print(f"Error loading checkpoint {checkpoint_file}: {e}")
        
        return all_samples

    def process_dataset(self, dataset_name: str = "yobro4619/mini-dataset", 
                       samples_per_split: Optional[int] = None,
                       output_dataset_name: str = "yobro4619/processed-final",
                       resume_from_checkpoints: bool = True) -> None:
        """Process the dataset and generate final questions based on original questions"""
        print(f"Loading dataset: {dataset_name}")
        
        try:
            dataset = load_dataset(dataset_name)
            print(f"Dataset loaded successfully. Splits: {list(dataset.keys())}")
            
            processed_splits = {}
            
            for split_name in dataset.keys():
                print(f"\nProcessing split: {split_name}")
                split_data = dataset[split_name]
                
                processed_samples = []
                if resume_from_checkpoints:
                    processed_samples = self.load_checkpoints(split_name)
                    print(f"Loaded {len(processed_samples)} samples from checkpoints")
                
                total_samples = len(split_data)
                if samples_per_split is None:
                    num_samples = total_samples
                    samples_to_process = list(range(total_samples))
                else:
                    num_samples = min(samples_per_split, total_samples)
                    random.seed(self.seed)
                    samples_to_process = random.sample(range(total_samples), num_samples)
                
                if resume_from_checkpoints and processed_samples:
                    processed_ids = {sample['id'] for sample in processed_samples}
                    samples_to_process = [idx for idx in samples_to_process 
                                        if split_data[idx]['id'] not in processed_ids]
                
                print(f"Processing {len(samples_to_process)} new samples (total target: {num_samples})")
                
                checkpoint_counter = len(processed_samples) // 20 + 1
                
                for i, idx in enumerate(tqdm(samples_to_process, desc=f"Processing {split_name}")):
                    sample = split_data[idx]
                    
                    try:
                        sample_id = sample['id']
                        original_question = sample['question']
                        
                        image = self.process_image(sample, idx)
                        if image is None:
                            print(f"Skipping sample {sample_id} due to image processing error")
                            continue
                        
                        result = self.generate_final_question(image, original_question, sample_id)
                        
                        processed_sample = {
                            'id': sample_id,
                            'original_question': original_question,
                            'image': image,
                            'final_question': result['final_question'],
                            'response': result['response']
                        }
                        
                        processed_samples.append(processed_sample)
                        
                        if len(processed_samples) % 20 == 0:
                            self.save_checkpoint(processed_samples, split_name, checkpoint_counter)
                            checkpoint_counter += 1
                        
                        time.sleep(0.5)
                        
                    except Exception as e:
                        print(f"Error processing sample {idx} in split {split_name}: {str(e)}")
                        continue
                
                if len(processed_samples) % 20 != 0:
                    self.save_checkpoint(processed_samples, split_name, checkpoint_counter)
                
                if processed_samples:
                    processed_splits[split_name] = Dataset.from_list(processed_samples)
                    print(f"Successfully processed {len(processed_samples)} samples for split {split_name}")
                else:
                    print(f"No samples were successfully processed for split {split_name}")
            
            if processed_splits:
                processed_dataset = DatasetDict(processed_splits)
                
                print(f"\nPushing processed dataset to: {output_dataset_name}")
                processed_dataset.push_to_hub(output_dataset_name)
                print("Dataset pushed successfully!")
                
                print("\n=== Processing Summary ===")
                for split_name, split_dataset in processed_splits.items():
                    print(f"{split_name}: {len(split_dataset)} samples processed")
                
                if self.problematic_samples:
                    print(f"\n=== Problematic Samples ({len(self.problematic_samples)}) ===")
                    for prob_sample in self.problematic_samples:
                        print(f"Sample ID: {prob_sample['sample_id']}")
                        print(f"Issue: {prob_sample['issue']}")
                        print(f"Final Question Empty: {prob_sample['final_question_empty']}")
                        print(f"Response Empty: {prob_sample['ground_truth_empty']}")
                        print("-" * 50)
                    
                    with open('problematic_samples_report.json', 'w') as f:
                        json.dump(self.problematic_samples, f, indent=2)
                    print("Problematic samples report saved to: problematic_samples_report.json")
                
            else:
                print("No samples were successfully processed. Dataset not created.")
                
        except Exception as e:
            print(f"Error processing dataset: {str(e)}")
            raise

def main():
    """Main function to run the dataset processing"""
    
    OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
    DATASET_NAME = "yobro4619/mini-dataset"
    OUTPUT_DATASET_NAME = "yobro4619/mini-final-gemini"
    SAMPLES_PER_SPLIT = None
    SITE_URL = "https://your-site.com"
    SITE_NAME = "VLM Dataset Processing"
    SEED = 42
    
    if not OPENROUTER_API_KEY:
        raise ValueError("Please set the OPENROUTER_API_KEY environment variable")
    
    processor = VLMDatasetProcessor(
        openrouter_api_key=OPENROUTER_API_KEY,
        site_url=SITE_URL,
        site_name=SITE_NAME
    )
    
    processor.process_dataset(
        dataset_name=DATASET_NAME,
        samples_per_split=SAMPLES_PER_SPLIT,
        output_dataset_name=OUTPUT_DATASET_NAME,
        resume_from_checkpoints=True
    )

if __name__ == "__main__":
    main()