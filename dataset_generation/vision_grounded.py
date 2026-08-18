"""  python direct_image_gen.py \
    --anannas_api_key YOUR_ANANNAS_API_KEY \
    --hf_token YOUR_HF_TOKEN \
    --dataset_name yobro4619/final_common_image_dataset \
    --output_dataset_name yobro4619/direct-difficult-questions"""

import os
import json
import random
import io
import argparse
import re
from typing import List, Dict, Optional, Any
import base64
from io import BytesIO
import numpy as np
from PIL import Image
from datasets import load_dataset, Dataset, DatasetDict
from tqdm import tqdm
import time
import requests

def set_seed(seed: int = 42):
    """Set seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

class VLMDirectImageProcessor:
    def __init__(self, anannas_api_key: str, hf_token: str,
                 seed: int = 42):
        """
        Initialize the VLM Direct Image Processor

        Args:
            anannas_api_key: Anannas API key
            hf_token: HuggingFace token for pushing datasets
            seed: Random seed for reproducibility
        """
        self.api_key = anannas_api_key
        self.hf_token = hf_token
        self.seed = seed
        set_seed(seed)
        self.model = "google/gemini-2.5-pro"
        self.api_url = "https://api.anannas.ai/v1/chat/completions"

        self.problematic_samples = []

        # System prompt for generating difficult questions directly from images
        self.system_prompt = """You are an expert AI assistant designed to craft **extremely challenging evaluation questions for Vision-Language Models (VLMs)**. Your task is to analyze an image and generate a **difficult, single query-based question** that requires genuine multimodal reasoning.

OBJECTIVE:
Create a **high-quality, image-dependent difficult question** along with its **complete ground truth answer**. The question must challenge a model's ability to perform **complex visual reasoning** — not solvable by text-only language models.

---

GUIDELINES FOR QUESTION GENERATION:

1. **Visual-Only Answerability**:
   - The question **must require direct, careful inspection of the image** to answer correctly.
   - **Do NOT describe or hint at visual elements in the question explicitly.**
   - Avoid leading or generic questions that could be guessed without visual input.
   - Make the question answerable ONLY by examining the image carefully.

2. **Complex Reasoning Required**:
   - The question should go **beyond surface-level understanding**.
   - Include reasoning that requires: visual trends analysis, spatial relations, visual logic, graphical interpretation, mathematical computation from visual features, comparative analysis, or multi-step deduction.
   - Require the model to combine multiple visual observations to arrive at the answer.
   - Avoid hallucinations; rely only on verifiable information visible in the image.

3. **Precise and Focused Query**:
   - The question must be a **concise, single query**, not a multi-part exam or narrative.
   - **Combine multiple reasoning needs into one challenging prompt**.
   - Avoid vague or open-ended phrasing.
   - Make it specific enough to have a clear, unambiguous answer.

4. **High Difficulty Level**:
   - The question should be hard enough to **differentiate between strong and weak VLMs**.
   - It should require careful observation and multi-step reasoning.
   - Not solvable through simple pattern matching, guessing, world knowledge alone, or heuristics.
   - Should test deep understanding of visual content.

5. **Ensure Objective & Verifiable Framing**:
   - The question should have a **clear, correct answer** — not open to interpretation.
   - Avoid vague, opinion-based, or subjective formulations.
   - Focus on facts, counts, relationships, measurements, or logical conclusions verifiable from the image.

---

GUIDELINES FOR GROUND TRUTH ANSWER:

- Provide **detailed step-by-step reasoning** based on visual elements and logical analysis.
- Clearly explain the visual observations that lead to the answer.
- Show the reasoning process a model should follow.
- End with a clear final answer using the format:

  `Final Answer: your_answer_here`

- Keep the answer:
  - **Verifiable** from the image
  - **Unambiguous** and precise
  - **Complete** with all necessary reasoning steps
  - Include **units** if applicable (numbers, measurements, etc.)
  - Use consistent formatting for easy extraction

Always ensure that the final answer is fully verifiable from the image alone and is objective, unambiguous, and reproducible. Do not generate questions with open-ended, descriptive, or opinion-based answers — only fact-based questions with a single, clear answer that can be checked and confirmed directly from the visual input.

---

RESPONSE FORMAT (strictly follow):

Final Question: [Insert the challenging query-based question here — do not describe the image explicitly]

Ground Truth Answer:
[Detailed step-by-step reasoning based on visual analysis]
Final Answer: [Insert final answer here]

---

REMEMBER:

You are building a benchmark to evaluate VLMs — your questions must:
- **Test a model's ability to perform advanced multimodal reasoning**
- **Discriminate between weak and strong models**
- **Demand careful image understanding and multi-step reasoning**
- **Be challenging but fair and answerable from the image**

Make sure **text-only models cannot answer correctly**, and **answers can be objectively validated**.
The difficulty should come from the complexity of reasoning required, not from ambiguity or tricks.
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

    def generate_question_from_image(self, image: Image.Image, sample_id: str,
                                    max_retries: int = 3) -> Dict[str, str]:
        """
        Generate a difficult question and complete response directly from the image using Gemini via Anannas.ai

        Args:
            image: PIL Image object
            sample_id: Sample ID for error tracking
            max_retries: Maximum number of API call retries

        Returns:
            Dictionary with 'final_question' and 'response' keys
        """
        for attempt in range(max_retries):
            try:
                image_base64 = self.encode_image_to_base64(image)
                data_url = f"data:image/jpeg;base64,{image_base64}"

                user_content = """Please carefully analyze the provided image and generate a challenging, difficult question that requires deep visual reasoning and multi-step analysis.

The question should be highly challenging and test advanced visual understanding capabilities. Then provide the complete ground truth answer with detailed reasoning in the specified format."""

                # Prepare API request
                headers = {
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json"
                }

                # Create messages with image and text
                messages = [
                    {
                        "role": "system",
                        "content": self.system_prompt
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": user_content},
                            {
                                "type": "image_url",
                                "image_url": {"url": data_url, "detail": "high"}
                            }
                        ]
                    }
                ]

                payload = {
                    "model": self.model,
                    "messages": messages,
                    "max_tokens": 8000
                }

                # Make API request
                api_response = requests.post(self.api_url, headers=headers, json=payload, timeout=120)

                # Check for 503 and retry
                if api_response.status_code == 503:
                    try:
                        error_json = api_response.json()
                        error_msg = error_json.get('error', {}).get('message', api_response.text)
                    except:
                        error_msg = api_response.text

                    print(f"  Service unavailable (503): {error_msg}")

                    if attempt < max_retries - 1:
                        wait_time = 5 * (attempt + 1)
                        print(f"  Waiting {wait_time}s before retry...")
                        time.sleep(wait_time)
                        continue
                    else:
                        return {
                            'final_question': f"ERROR 503 after retries for sample {sample_id}: {error_msg}",
                            'response': "Error in processing - service unavailable"
                        }

                # Check for other error status codes
                if api_response.status_code != 200:
                    try:
                        error_json = api_response.json()
                        error_msg = error_json.get('error', {}).get('message', api_response.text)
                    except:
                        error_msg = api_response.text

                    print(f"  API error {api_response.status_code}: {error_msg}")

                    if attempt < max_retries - 1:
                        wait_time = 3 * (attempt + 1)
                        print(f"  Retrying after {wait_time}s...")
                        time.sleep(wait_time)
                        continue
                    else:
                        return {
                            'final_question': f"ERROR {api_response.status_code} for sample {sample_id}: {error_msg}",
                            'response': "Error in processing - API error"
                        }

                # Parse successful response
                try:
                    response_json = api_response.json()
                    response = response_json['choices'][0]['message']['content']
                    return self.parse_response_enhanced(response, sample_id)
                except (KeyError, IndexError) as e:
                    print(f"  Error parsing response: {e}")
                    print(f"  Full response: {api_response.text[:500]}")
                    return {
                        'final_question': f"ERROR parsing response for sample {sample_id}: {e}",
                        'response': f"Error in parsing. Response: {api_response.text[:200]}"
                    }

            except requests.exceptions.Timeout:
                print(f"  Timeout error during API request for sample {sample_id} (timeout: 120s)")
                if attempt < max_retries - 1:
                    print(f"  Retrying...")
                    time.sleep(3)
                    continue
                return {
                    'final_question': f"ERROR: Request timeout for sample {sample_id} after {max_retries} attempts",
                    'response': "Error in processing - timeout"
                }

            except requests.exceptions.RequestException as e:
                print(f"  Request exception for sample {sample_id}: {type(e).__name__}: {str(e)}")
                if attempt < max_retries - 1:
                    wait_time = 3 * (attempt + 1)
                    print(f"  Retrying after {wait_time}s...")
                    time.sleep(wait_time)
                    continue
                return {
                    'final_question': f"ERROR RequestException for sample {sample_id}: {type(e).__name__}: {str(e)}",
                    'response': "Error in processing - request exception"
                }

            except Exception as e:
                print(f"  Unexpected error for sample {sample_id}: {type(e).__name__}: {str(e)}")
                import traceback
                print(f"  Traceback: {traceback.format_exc()}")
                return {
                    'final_question': f"ERROR {type(e).__name__} for sample {sample_id}: {str(e)}",
                    'response': "Error in processing - unexpected error"
                }

        return {
            'final_question': f"ERROR: Max retries ({max_retries}) exceeded for sample {sample_id}",
            'response': "Error in processing - max retries exceeded"
        }

    def extract_ground_truth(self, response: str) -> str:
        """
        Extract the final answer from the response.
        Looks for "Final Answer:" pattern and extracts everything after it.

        Args:
            response: The complete response text

        Returns:
            The extracted ground truth answer, or empty string if not found
        """
        # Try multiple patterns to find Final Answer
        patterns = [
            r'Final Answer:\s*(.+?)(?:\n\n|\Z)',  # Final Answer: followed by content until double newline or end
            r'Final Answer:\s*(.+)',              # Final Answer: followed by rest of line
            r'\*\*Final Answer:\*\*\s*(.+)',      # **Final Answer:** markdown format
        ]

        for pattern in patterns:
            match = re.search(pattern, response, re.IGNORECASE | re.DOTALL)
            if match:
                answer = match.group(1).strip()
                # Clean up any trailing markdown or extra whitespace
                answer = re.sub(r'\s*\n.*', '', answer)  # Take only first line after Final Answer
                answer = answer.strip('*').strip()  # Remove any markdown bold markers
                if answer:
                    return answer

        # Fallback: look for the last line that might contain the answer
        lines = response.strip().split('\n')
        for line in reversed(lines):
            line = line.strip()
            if line and not line.startswith('#') and not line.startswith('*'):
                # Check if it looks like a final answer line
                if 'final answer' in line.lower():
                    parts = line.split(':', 1)
                    if len(parts) > 1:
                        return parts[1].strip().strip('*').strip()

        return ""

    def parse_response_enhanced(self, response: str, sample_id: str) -> Dict[str, str]:
        """Enhanced parsing with multiple fallback strategies"""
        try:
            lines = response.strip().split('\n')

            final_question = ""
            ground_truth = ""

            # Strategy 1: Look for exact patterns
            for i, line in enumerate(lines):
                if line.strip().lower().startswith('final question:'):
                    final_question = line.split(':', 1)[1].strip()
                    break

            # Find ground truth answer
            for i, line in enumerate(lines):
                if line.strip().lower().startswith('ground truth answer:'):
                    ground_truth_lines = [line.split(':', 1)[1].strip()]
                    for j in range(i + 1, len(lines)):
                        ground_truth_lines.append(lines[j])
                    ground_truth = '\n'.join(ground_truth_lines).strip()
                    break

            # Strategy 2: Case-insensitive pattern matching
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

            # Strategy 3: Look for question patterns
            if not final_question:
                for line in lines:
                    if line.strip().endswith('?') and len(line.strip()) > 10:
                        final_question = line.strip()
                        break

            # Strategy 4: Look for answer patterns
            if not ground_truth:
                for i, line in enumerate(lines):
                    if 'answer' in line.lower() and ':' in line:
                        ground_truth_lines = [line.split(':', 1)[1].strip()]
                        for j in range(i + 1, len(lines)):
                            ground_truth_lines.append(lines[j])
                        ground_truth = '\n'.join(ground_truth_lines).strip()
                        break

            # Strategy 5: Split by common separators
            if not final_question or not ground_truth:
                sections = response.split('\n\n')
                if len(sections) >= 2:
                    if not final_question:
                        potential_q = sections[0].strip()
                        if potential_q.endswith('?'):
                            final_question = potential_q
                    if not ground_truth:
                        ground_truth = sections[-1].strip()

            # Final validation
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
        checkpoint_dir = "checkpoints_direct"
        os.makedirs(checkpoint_dir, exist_ok=True)

        checkpoint_file = os.path.join(checkpoint_dir, f"{split_name}_checkpoint_{checkpoint_num}.json")

        # Convert PIL images to base64 for JSON serialization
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
        checkpoint_dir = "checkpoints_direct"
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

                # Convert base64 strings back to PIL images
                for sample in samples:
                    if 'image' in sample and isinstance(sample['image'], str):
                        image_data = base64.b64decode(sample['image'])
                        sample['image'] = Image.open(BytesIO(image_data))

                all_samples.extend(samples)
                print(f"Loaded checkpoint: {checkpoint_file} ({len(samples)} samples)")
            except Exception as e:
                print(f"Error loading checkpoint {checkpoint_file}: {e}")

        return all_samples

    def process_dataset(self, dataset_name: str = "yobro4619/final_common_image_dataset",
                       samples_per_split: Optional[int] = None,
                       output_dataset_name: str = "yobro4619/direct-image-difficult-questions",
                       resume_from_checkpoints: bool = True) -> None:
        """
        Process the dataset and generate difficult questions directly from images

        Args:
            dataset_name: Name of the input dataset
            samples_per_split: Number of samples to process per split (None for all)
            output_dataset_name: Name of the output dataset
            resume_from_checkpoints: Whether to resume from existing checkpoints
        """
        print(f"Loading dataset: {dataset_name}")

        try:
            # Load the dataset
            dataset = load_dataset(dataset_name)
            print(f"Dataset loaded successfully. Splits: {list(dataset.keys())}")

            processed_splits = {}

            for split_name in dataset.keys():
                print(f"\nProcessing split: {split_name}")
                split_data = dataset[split_name]

                # Load existing checkpoints if resuming
                processed_samples = []
                if resume_from_checkpoints:
                    processed_samples = self.load_checkpoints(split_name)
                    print(f"Loaded {len(processed_samples)} samples from checkpoints")

                # Determine which samples to process
                total_samples = len(split_data)
                if samples_per_split is None:
                    num_samples = total_samples
                    samples_to_process = list(range(total_samples))
                else:
                    num_samples = min(samples_per_split, total_samples)
                    random.seed(self.seed)
                    samples_to_process = random.sample(range(total_samples), num_samples)

                # Remove already processed samples if resuming
                if resume_from_checkpoints and processed_samples:
                    processed_ids = {sample['id'] for sample in processed_samples}
                    samples_to_process = [idx for idx in samples_to_process
                                        if split_data[idx]['id'] not in processed_ids]

                print(f"Processing {len(samples_to_process)} new samples (total target: {num_samples})")

                # Process remaining samples
                checkpoint_interval = 10  # Save checkpoint every 10 samples
                checkpoint_counter = len(processed_samples) // checkpoint_interval + 1

                for i, idx in enumerate(tqdm(samples_to_process, desc=f"Processing {split_name}")):
                    sample = split_data[idx]

                    try:
                        # Extract data from sample
                        sample_id = sample.get('id', f"sample_{idx}")

                        # Process image with robust handling
                        image = self.process_image(sample, idx)
                        if image is None:
                            print(f"Skipping sample {sample_id} due to image processing error")
                            continue

                        # Generate question and response directly from image
                        result = self.generate_question_from_image(image, sample_id)

                        # Extract ground truth from response
                        ground_truth = self.extract_ground_truth(result['response'])

                        # Create processed sample
                        processed_sample = {
                            'id': sample_id,
                            'image': image,
                            'final_question': result['final_question'],
                            'response': result['response'],
                            'ground_truth': ground_truth
                        }

                        processed_samples.append(processed_sample)

                        # Save checkpoint every checkpoint_interval samples
                        if len(processed_samples) % checkpoint_interval == 0:
                            self.save_checkpoint(processed_samples, split_name, checkpoint_counter)
                            checkpoint_counter += 1

                        # Small delay to avoid rate limiting
                        time.sleep(0.5)

                    except Exception as e:
                        print(f"Error processing sample {idx} in split {split_name}: {str(e)}")
                        continue

                # Save final checkpoint if there are remaining samples
                if len(processed_samples) % checkpoint_interval != 0:
                    self.save_checkpoint(processed_samples, split_name, checkpoint_counter)

                # Create processed split
                if processed_samples:
                    processed_splits[split_name] = Dataset.from_list(processed_samples)
                    print(f"Successfully processed {len(processed_samples)} samples for split {split_name}")
                else:
                    print(f"No samples were successfully processed for split {split_name}")

            # Create and push the processed dataset
            if processed_splits:
                processed_dataset = DatasetDict(processed_splits)

                print(f"\nPushing processed dataset to: {output_dataset_name}")

                # Login to HuggingFace
                from huggingface_hub import login
                login(token=self.hf_token)

                processed_dataset.push_to_hub(output_dataset_name)
                print("Dataset pushed successfully!")

                # Print summary
                print("\n=== Processing Summary ===")
                for split_name, split_dataset in processed_splits.items():
                    print(f"{split_name}: {len(split_dataset)} samples processed")

                # Report problematic samples
                if self.problematic_samples:
                    print(f"\n=== Problematic Samples ({len(self.problematic_samples)}) ===")
                    for prob_sample in self.problematic_samples:
                        print(f"Sample ID: {prob_sample['sample_id']}")
                        print(f"Issue: {prob_sample['issue']}")
                        print(f"Final Question Empty: {prob_sample.get('final_question_empty', False)}")
                        print(f"Response Empty: {prob_sample.get('ground_truth_empty', False)}")
                        print("-" * 50)

                    # Save problematic samples report
                    with open('problematic_samples_report_direct.json', 'w') as f:
                        json.dump(self.problematic_samples, f, indent=2)
                    print("Problematic samples report saved to: problematic_samples_report_direct.json")

            else:
                print("No samples were successfully processed. Dataset not created.")

        except Exception as e:
            print(f"Error processing dataset: {str(e)}")
            raise

def main():
    """Main function to run the dataset processing"""
    parser = argparse.ArgumentParser(description="Generate difficult questions directly from images")
    parser.add_argument("--anannas_api_key", type=str, required=True,
                       help="Anannas API key")
    parser.add_argument("--hf_token", type=str, required=True,
                       help="HuggingFace token for pushing datasets")
    parser.add_argument("--dataset_name", type=str,
                       default="yobro4619/final_common_image_dataset",
                       help="Input dataset name")
    parser.add_argument("--output_dataset_name", type=str,
                       default="yobro4619/direct-image-difficult-questions",
                       help="Output dataset name")
    parser.add_argument("--samples_per_split", type=int, default=None,
                       help="Number of samples to process per split (None for all)")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed for reproducibility")
    parser.add_argument("--resume", action="store_true", default=True,
                       help="Resume from checkpoints")

    args = parser.parse_args()

    print(f"Using model: google/gemini-2.5-pro via Anannas.ai")
    print(f"Processing dataset: {args.dataset_name}")
    print(f"Output will be saved to: {args.output_dataset_name}")

    # Initialize processor
    processor = VLMDirectImageProcessor(
        anannas_api_key=args.anannas_api_key,
        hf_token=args.hf_token,
        seed=args.seed
    )

    # Process dataset
    processor.process_dataset(
        dataset_name=args.dataset_name,
        samples_per_split=args.samples_per_split,
        output_dataset_name=args.output_dataset_name,
        resume_from_checkpoints=args.resume
    )

if __name__ == "__main__":
    main()
