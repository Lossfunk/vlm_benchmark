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
from google import genai
from google.genai import types
from tqdm import tqdm
import time
from huggingface_hub import login

login(os.getenv("HF_TOKEN", ""))

def set_seed(seed: int = 42):
    """Set seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

class VLMDatasetProcessor:
    def __init__(self, gemini_api_keys: List[str], model_name: str = "gemini-2.5-pro", seed: int = 42):
        """
        Initialize the VLM Dataset Processor
        
        Args:
            gemini_api_keys: List of Gemini API keys
            model_name: Gemini model name to use
            seed: Random seed for reproducibility
        """
        self.api_keys = gemini_api_keys
        self.current_key_index = 0
        self.model_name = model_name
        self.seed = seed
        set_seed(seed)
        
        # Initialize client with first key
        self.client = self._create_client(self.api_keys[self.current_key_index])
        
        # Track problematic samples
        self.problematic_samples = []
        # Track None response samples
        self.none_response_samples = []
        
        # System prompt for generating final questions
        self.system_prompt = """You are an expert AI assistant designed to craft **challenging evaluation questions for Vision-Language Models (VLMs)**. Your task is to generate a **final, tough, single query-based question** that requires genuine multimodal reasoning using the image and a given set of sub-questions.
OBJECTIVE:
Create a **high-quality, image-dependent final question** along with its **ground truth answer**. The final question must challenge a model's ability to perform **complex visual reasoning** — not solvable by text-only language models.
---

GUIDELINES FOR FINAL QUESTION GENERATION:

1. **Synthesize Information**:
   - Integrate all key concepts from the provided sub-questions (randomly pick 5 if provided more).
   - The final question should **combine these aspects into one compact, unified query**.

2. **Visual-Only Answerability**:
   - The question **must require direct inspection of the image** to answer correctly and keep it as much concised but diffuclt as possible.
   - **Do NOT describe or hint at visual elements in the question strictly.**
   - Avoid leading or generic questions that could be guessed by a language model without visual input.

3. **Complex Reasoning Required**:
   - The question should go **beyond surface-level understanding**: include reasoning steps like visual trends, spatial relations, visual logic, graphical interpretation, or mathematical computation from visual features.
   - Avoid hallucinations; rely only on verifiable information from the image and sub-questions.

4. **Precise and Focused Query**:
   - The question must be a **concise query**, not a multi-part exam or narrative.
   - Do **not break the question into sub-questions**, but **combine reasoning needs into a single, challenging prompt**.
   - Avoid vague or open-ended phrasing.

5. **Appropriate Difficulty**:
   - The question should be hard enough to **differentiate between strong and weak VLMs**.
   - Ensure it's not solvable through guessing, world knowledge, or heuristics alone.

6. **Ensure Objective & Verifiable Framing**:
  - The final question should have a **clear, correct answer** — not open to interpretation.
  - Avoid vague, opinion-based, or subjective formulations.

---

GUIDELINES FOR GROUND TRUTH ANSWER:

- **Step-by-step reasoning** (if needed) based on visual elements and sub-question context.
- End with a clear final answer using the format:

  `Final Answer: your_answer_here`

- Keep the answer:
  - **Verifiable**
  - **Unambiguous**
  - Include **units**, if applicable
  - Use consistent formatting for easy extraction

Always ensure that the final answer is fully verifiable from the image alone and is objective, unambiguous, and reproducible. Do not generate questions with open-ended, descriptive, or opinion-based answers — only fact-based questions with a single, clear answer that can be checked and confirmed directly from the visual input.

---
RESPONSE FORMAT (strictly follow):

Final Question: [Insert the query-based final question here — do not describe the image]

Ground Truth Answer:
[Brief reasoning if necessary]  
Final Answer: [Insert final answer here]

---

REMEMBER:

You are building a benchmark to evaluate VLMs — your questions must **test a model's ability to perform advanced multimodal reasoning**, **discriminate between weak and strong models**, and **demand image understanding**. 
Make sure **text-only models cannot answer correctly**, and **answers can be objectively validated**.
"""

    def _create_client(self, api_key: str):
        """Create Gemini client with given API key"""
        client = genai.Client(api_key=api_key)
        return client

    def _switch_to_next_key(self):
        """Switch to the next API key in the list"""
        self.current_key_index = (self.current_key_index + 1) % len(self.api_keys)
        self.client = self._create_client(self.api_keys[self.current_key_index])
        print(f"Switched to API key {self.current_key_index + 1}")

    def _is_rate_limit_error(self, error: Exception) -> bool:
        """Check if the error is a rate limit error"""
        error_str = str(error).lower()
        return any(keyword in error_str for keyword in [
            'rate limit', 'rate_limit', 'too many requests', 'quota', 'limit exceeded',
            'resource_exhausted', 'quota exceeded', 'requests per minute'
        ])

    def process_image(self, item: Dict[str, Any], index: int) -> Optional[Image.Image]:
        """Process image from dataset item with robust handling"""
        image = None
        
        # Check for decoded_image first (common in some datasets)
        if "decoded_image" in item:
            if isinstance(item["decoded_image"], (bytes, np.ndarray)):
                if isinstance(item["decoded_image"], bytes):
                    try:
                        image = Image.open(io.BytesIO(item["decoded_image"]))
                    except Exception as e:
                        print(f"Error opening image from bytes at index {index}: {e}")
                        return None
                else:  # numpy array
                    try:
                        image = Image.fromarray(item["decoded_image"])
                    except Exception as e:
                        print(f"Error creating image from numpy array at index {index}: {e}")
                        return None
                        
                # Convert to RGB if necessary
                if image and image.mode != 'RGB':
                    image = image.convert('RGB')
                    
            elif isinstance(item["decoded_image"], Image.Image):
                image = item["decoded_image"]
                if image.mode != 'RGB':
                    image = image.convert('RGB')
            else:
                print(f"Unsupported decoded_image type: {type(item['decoded_image'])} at index {index}")
                return None
                
        # Check for regular image field
        elif "image" in item:
            image = item["image"]
            if isinstance(image, Image.Image):
                if image.mode != 'RGB':
                    image = image.convert('RGB')
            elif isinstance(image, (bytes, np.ndarray)):
                # Handle bytes or numpy arrays in image field
                if isinstance(image, bytes):
                    try:
                        image = Image.open(io.BytesIO(image))
                    except Exception as e:
                        print(f"Error opening image from bytes at index {index}: {e}")
                        return None
                else:  # numpy array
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
        
        # Validate image
        if image is None:
            print(f"Failed to process image at index {index}")
            return None
            
        # Ensure image is in RGB mode (final check)
        if image.mode != 'RGB':
            try:
                image = image.convert('RGB')
            except Exception as e:
                print(f"Error converting image to RGB at index {index}: {e}")
                return None
        
        return image

    def prepare_subquestions_text(self, subquestions: List[Dict[str, str]]) -> str:
        """Format sub-questions for the prompt"""
        # If more than 5 sub-questions, randomly select 5
        if len(subquestions) > 5:
            random.seed(self.seed)
            subquestions = random.sample(subquestions, 5)
        
        formatted_subquestions = []
        for i, sq in enumerate(subquestions, 1):
            formatted_subquestions.append(f"{i}. Question: {sq['question']}\n   Answer: {sq['answer']}")
        
        return "Sub-questions and their answers:\n" + "\n".join(formatted_subquestions)

    def generate_final_question(self, image: Image.Image, subquestions: List[Dict[str, str]], 
                              original_question: str, sample_id: str, max_retries: int = 3) -> Dict[str, str]:
        """
        Generate final question and response using Gemini API with multiple API key support
        
        Args:
            image: PIL Image object
            subquestions: List of sub-question dictionaries
            original_question: Original question from dataset
            sample_id: Sample ID for error tracking
            max_retries: Maximum number of API call retries per key
            
        Returns:
            Dictionary with 'final_question' and 'response' keys
        """
        for key_attempt in range(len(self.api_keys)):
            print(f"Trying API key {self.current_key_index + 1}/{len(self.api_keys)} for sample {sample_id}")

        # Try with current API key first (2 extra attempts for None responses)
            for attempt in range(max_retries + 2):
                try:
                    # Prepare sub-questions text
                    subquestions_text = self.prepare_subquestions_text(subquestions)
                
                    # Create user message
                    user_content = f"""Please analyze the provided image and sub-questions to generate a challenging final question.

{subquestions_text}

Based on the image and these sub-questions, create a comprehensive final question that combines multiple aspects and requires deep visual reasoning. Then provide the ground truth answer in the specified format."""

                    # Create message content with image and text
                    message_content = [
                        self.system_prompt,
                        user_content,
                        image
                    ]
                
                    # Make API call with system prompt
                    response = self.client.models.generate_content(
                        model=self.model_name,
                        contents=message_content,
                        config=types.GenerateContentConfig(
                            temperature=0.7,
                            top_p=0.9,
                            top_k=32,
                            max_output_tokens=2048,
                            safety_settings=[
                                types.SafetySetting(
                                    category=types.HarmCategory.HARM_CATEGORY_HARASSMENT,
                                    threshold=types.HarmBlockThreshold.BLOCK_NONE,
                                ),
                                types.SafetySetting(
                                    category=types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
                                    threshold=types.HarmBlockThreshold.BLOCK_NONE,
                                ),
                                types.SafetySetting(
                                   category=types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
                                    threshold=types.HarmBlockThreshold.BLOCK_NONE,
                                ),
                                types.SafetySetting(
                                    category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
                                    threshold=types.HarmBlockThreshold.BLOCK_NONE,
                                ),
                                types.SafetySetting(
                                    category=types.HarmCategory.HARM_CATEGORY_CIVIC_INTEGRITY,
                                    threshold=types.HarmBlockThreshold.BLOCK_NONE,
                                ),
                            ]
                        )
                    )
                
                    # Check if response is None or empty
                    if response is None or not hasattr(response, 'text') or response.text is None:
                        print(f"Received None response for sample {sample_id}, attempt {attempt + 1}")
                        if attempt < max_retries + 1:  # Try 2 more times before giving up
                            time.sleep(2)
                            continue
                        else:
                            print(f"All attempts returned None for sample {sample_id}, saving as None")
                            self.none_response_samples.append({
                                'sample_id': sample_id,
                                'split': 'unknown',  # Will be updated in calling function
                                'attempts': attempt + 1,
                                'final_api_key': self.current_key_index + 1
                            })
                            return {
                                'final_question': "None",
                                'response': "None"
                            }
                
                    # Extract response text
                    response_text = response.text

                    # Additional check for empty response text
                    if not response_text or response_text.strip() == "":
                        print(f"Received empty response text for sample {sample_id}, attempt {attempt + 1}")
                        if attempt < max_retries + 1:  # Try 2 more times before giving up
                            time.sleep(2)
                            continue
                        else:
                            print(f"All attempts returned empty response for sample {sample_id}, saving as None")
                            self.none_response_samples.append({
                                'sample_id': sample_id,
                                'split': 'unknown',  # Will be updated in calling function
                                'attempts': attempt + 1,
                                'final_api_key': self.current_key_index + 1
                            })
                            return {
                                'final_question': "None",
                                'response': "None"
                            }
                
                # Parse the response to extract final question and response
                    result = self.parse_response_enhanced(response_text, sample_id)
                
                # Check if parsing returned None values
                    if result['final_question'] == "None" or result['response'] == "None":
                        print(f"Parsing returned None for sample {sample_id}, attempt {attempt + 1}")
                        if attempt < max_retries + 1:  # Try 2 more times before giving up
                            time.sleep(2)
                            continue
                        else:
                            print(f"All attempts resulted in None after parsing for sample {sample_id}")
                            self.none_response_samples.append({
                                'sample_id': sample_id,
                                'split': 'unknown',  # Will be updated in calling function
                                'attempts': attempt + 1,
                                'final_api_key': self.current_key_index + 1
                            })
                            return {
                                'final_question': "None",
                                'response': "None"
                            }
                
                # Add delay after successful inference
                    time.sleep(0.3)  # Reduced delay for Gemini API
                
                    return result
                
                except Exception as e:
                    error_msg = str(e)
                    print(f"API Key {self.current_key_index + 1}, Attempt {attempt + 1} failed for sample {sample_id}: {error_msg}")
                
                # Check if it's a rate limit error
                    if self._is_rate_limit_error(e):
                        if attempt < max_retries + 1:
                            print(f"Rate limit detected. Retrying in 5 seconds...")
                            time.sleep(5)
                        else:
                            print(f"Rate limit exceeded after {max_retries + 2} attempts for API key {self.current_key_index + 1}")
                            break
                    else:
                        # For non-rate-limit errors, use exponential backoff
                        if attempt < max_retries + 1:
                            wait_time = (2 ** attempt) * 2  # 2, 4, 8 seconds
                            print(f"Retrying in {wait_time} seconds...")
                            time.sleep(wait_time)
                        else:
                            print(f"All attempts failed after {max_retries + 2} attempts")
                            break

            if key_attempt < len(self.api_keys) - 1:
                print(f"Switching to next API key...")
                self._switch_to_next_key()
                time.sleep(5)  # Wait before trying next key
            else:
                print(f"All API keys exhausted for sample {sample_id}")
        
        # Don't switch API keys for None responses, just return None
        print(f"All API keys failed for sample {sample_id}, saving as None")
        self.none_response_samples.append({
            'sample_id': sample_id,
            'split': 'unknown',  # Will be updated in calling function
            'attempts': max_retries + 2,
            'final_api_key': self.current_key_index + 1
        })
        
        return {
            'final_question': "None",
            'response': "None"
        }

    def parse_response_enhanced(self, response: str, sample_id: str) -> Dict[str, str]:
        """Enhanced parsing with multiple fallback strategies and None handling"""
        try:
            # Check if response is None or empty
            if response is None:
                print(f"Warning: Response is None for sample {sample_id}")
                return {
                    'final_question': "None",
                    'response': "None"
                }
            
            # Convert to string and strip safely
            response_str = str(response).strip() if response is not None else ""
            
            if not response_str:
                print(f"Warning: Empty response for sample {sample_id}")
                return {
                    'final_question': "None",
                    'response': "None"
                }
            
            lines = response_str.split('\n')
            
            final_question = ""
            ground_truth = ""
            
            # Strategy 1: Look for exact patterns
            for i, line in enumerate(lines):
                line_str = str(line).strip() if line is not None else ""
                if line_str.lower().startswith('final question:'):
                    final_question = line_str.split(':', 1)[1].strip() if ':' in line_str else ""
                    break
            
            # Find ground truth answer
            for i, line in enumerate(lines):
                line_str = str(line).strip() if line is not None else ""
                if line_str.lower().startswith('ground truth answer:'):
                    # Collect all lines from this point as the answer might be multi-line
                    ground_truth_lines = [line_str.split(':', 1)[1].strip() if ':' in line_str else ""]
                    for j in range(i + 1, len(lines)):
                        next_line = str(lines[j]) if lines[j] is not None else ""
                        ground_truth_lines.append(next_line)
                    ground_truth = '\n'.join(ground_truth_lines).strip()
                    break
            
            # Strategy 2: Case-insensitive pattern matching
            if not final_question:
                for line in lines:
                    line_str = str(line) if line is not None else ""
                    if 'final question' in line_str.lower() and ':' in line_str:
                        final_question = line_str.split(':', 1)[1].strip()
                        break
            
            if not ground_truth:
                for i, line in enumerate(lines):
                    line_str = str(line) if line is not None else ""
                    if 'ground truth' in line_str.lower() and ':' in line_str:
                        ground_truth_lines = [line_str.split(':', 1)[1].strip()]
                        for j in range(i + 1, len(lines)):
                            next_line = str(lines[j]) if lines[j] is not None else ""
                            ground_truth_lines.append(next_line)
                        ground_truth = '\n'.join(ground_truth_lines).strip()
                        break
            
            # Strategy 3: Look for question patterns
            if not final_question:
                for line in lines:
                    line_str = str(line).strip() if line is not None else ""
                    if line_str.endswith('?') and len(line_str) > 10:
                        final_question = line_str
                        break
            
            # Strategy 4: Look for answer patterns
            if not ground_truth:
                for i, line in enumerate(lines):
                    line_str = str(line) if line is not None else ""
                    if 'answer' in line_str.lower() and ':' in line_str:
                        ground_truth_lines = [line_str.split(':', 1)[1].strip()]
                        for j in range(i + 1, len(lines)):
                            next_line = str(lines[j]) if lines[j] is not None else ""
                            ground_truth_lines.append(next_line)
                        ground_truth = '\n'.join(ground_truth_lines).strip()
                        break
            
            # Strategy 5: Split by common separators
            if not final_question or not ground_truth:
                # Try splitting by double newlines
                sections = response_str.split('\n\n')
                if len(sections) >= 2:
                    if not final_question:
                        # First section might be the question
                        potential_q = str(sections[0]).strip() if sections[0] is not None else ""
                        if potential_q.endswith('?'):
                            final_question = potential_q
                    if not ground_truth:
                        # Last section might be the answer
                        ground_truth = str(sections[-1]).strip() if sections[-1] is not None else ""
            
            # Final check: if either is still empty, set to None
            if not final_question.strip():
                print(f"Warning: Could not extract final_question for sample {sample_id}")
                final_question = "None"
            
            if not ground_truth.strip():
                print(f"Warning: Could not extract ground_truth for sample {sample_id}")
                ground_truth = "None"
            
            # Record problematic sample if either is None
            if final_question == "None" or ground_truth == "None":
                self.problematic_samples.append({
                    'sample_id': sample_id,
                    'issue': 'Failed to extract question or answer',
                    'final_question_none': final_question == "None",
                    'ground_truth_none': ground_truth == "None"
                })
            
            return {
                'final_question': final_question,
                'response': ground_truth
            }
            
        except Exception as e:
            print(f"Error parsing response for sample {sample_id}: {str(e)}")
            
            # Record problematic sample
            self.problematic_samples.append({
                'sample_id': sample_id,
                'issue': f'Parsing error: {str(e)}',
                'final_question_none': True,
                'ground_truth_none': True
            })
            
            return {
                'final_question': "None",
                'response': "None"
            }

    def encode_image_to_base64(self, image: Image.Image) -> str:
        """Convert PIL Image to base64 string for JSON serialization"""
        try:
            buffered = BytesIO()
            # Image should already be in RGB format from process_image
            # But add a safety check
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Save as JPEG with good quality
            image.save(buffered, format="JPEG", quality=95)
            img_str = base64.b64encode(buffered.getvalue()).decode()
            return img_str
        except Exception as e:
            print(f"Error encoding image to base64: {e}")
            raise

    def save_checkpoint(self, processed_samples: List[Dict], split_name: str, checkpoint_num: int):
        """Save checkpoint of processed samples"""
        checkpoint_dir = "checkpoints"
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        checkpoint_file = os.path.join(checkpoint_dir, f"{split_name}_checkpoint_{checkpoint_num}.json")
        
        # Convert PIL images to base64 for JSON serialization
        serializable_samples = []
        for sample in processed_samples:
            serializable_sample = sample.copy()
            if 'image' in serializable_sample and isinstance(serializable_sample['image'], Image.Image):
                # Convert image to base64 string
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
        checkpoint_files.sort()  # Ensure proper order
        
        for checkpoint_file in checkpoint_files:
            checkpoint_path = os.path.join(checkpoint_dir, checkpoint_file)
            try:
                with open(checkpoint_path, 'r') as f:
                    samples = json.load(f)
                    
                # Convert base64 strings back to PIL images
                for sample in samples:
                    if 'image' in sample and isinstance(sample['image'], str):
                        # Decode base64 string back to PIL image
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
        """
        Process the dataset and generate final questions
        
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
                checkpoint_counter = len(processed_samples) // 20 + 1
                
                for i, idx in enumerate(tqdm(samples_to_process, desc=f"Processing {split_name}")):
                    sample = split_data[idx]
                    
                    try:
                        # Extract data from sample with new column names
                        sample_id = sample['id']
                        question = sample['base_question']
                        # Changed column name from 'subquestions' to 'new_subquestions'
                        subquestions = sample['new_subquestions']
                        answer = sample['base_answer']

                        sample_id = str(sample_id) if sample_id is not None else ""
                        question = str(question) if question is not None else ""
                        answer = str(answer) if answer is not None else ""
                        
                        # Process image with robust handling
                        image = self.process_image(sample, idx)
                        if image is None:
                            print(f"Skipping sample {sample_id} due to image processing error")
                            continue
                        
                        # Generate final question and response
                        result = self.generate_final_question(image, subquestions, question, sample_id)
                        
                        # Update none response samples with split information
                        for none_sample in self.none_response_samples:
                            if none_sample['sample_id'] == sample_id and none_sample['split'] == 'unknown':
                                none_sample['split'] = split_name
                        
                        # Create processed sample with new column names
                        processed_sample = {
                            'id': sample_id,
                            'base_question': question,
                            'base_answer': answer,
                            'image': image,
                            'new_subquestions': subquestions,  # Keep original subquestions
                            'final_question': result['final_question'],  # Changed column name
                            'response': result['response']  # Changed column name
                        }
                        
                        processed_samples.append(processed_sample)
                        
                        # Save checkpoint every 20 samples
                        if len(processed_samples) % 20 == 0:
                            self.save_checkpoint(processed_samples, split_name, checkpoint_counter)
                            checkpoint_counter += 1
                        
                    except Exception as e:
                        print(f"Error processing sample {idx} in split {split_name}: {str(e)}")
                        continue
                
                # Save final checkpoint if there are remaining samples
                if len(processed_samples) % 20 != 0:
                    self.save_checkpoint(processed_samples, split_name, checkpoint_counter)

                # Create processed split
                if processed_samples:
                    for sample in processed_samples:
                        sample['id'] = str(sample['id']) if sample['id'] is not None else ""
                        sample['base_question'] = str(sample['base_question']) if sample['base_question'] is not None else ""
                        sample['base_answer'] = str(sample['base_answer']) if sample['base_answer'] is not None else ""
                        sample['final_question'] = str(sample['final_question']) if sample['final_question'] is not None else ""
                        sample['response'] = str(sample['response']) if sample['response'] is not None else ""
                    processed_splits[split_name] = Dataset.from_list(processed_samples)
                    print(f"Successfully processed {len(processed_samples)} samples for split {split_name}")
                else:
                    print(f"No samples were successfully processed for split {split_name}")
            
            # Create and push the processed dataset
            if processed_splits:
                processed_dataset = DatasetDict(processed_splits)
                
                print(f"\nPushing processed dataset to: {output_dataset_name}")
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
                        print(f"Final Question None: {prob_sample.get('final_question_none', False)}")
                        print(f"Response None: {prob_sample.get('ground_truth_none', False)}")
                        print("-" * 50)
                    
                    # Save problematic samples report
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
    
    # Configuration - Multiple Gemini API keys
    GEMINI_API_KEYS = [
        os.getenv("GEMINI_API_KEY_1", ""),
        os.getenv("GEMINI_API_KEY_2", ""),
        os.getenv("GEMINI_API_KEY_3", ""),
        os.getenv("GEMINI_API_KEY_4", ""),
        os.getenv("GEMINI_API_KEY_5", ""),
        os.getenv("GEMINI_API_KEY_6", ""),
        os.getenv("GEMINI_API_KEY_7", ""),
        os.getenv("GEMINI_API_KEY_8", ""),
        os.getenv("GEMINI_API_KEY_9", ""),
        os.getenv("GEMINI_API_KEY_10", ""),
        os.getenv("GEMINI_API_KEY_11", ""),
        os.getenv("GEMINI_API_KEY_12", "")
    ]
    # Filter out empty keys
    GEMINI_API_KEYS = [key for key in GEMINI_API_KEYS if key]
    
    DATASET_NAME = "yobro4619/base_image_samples"
    OUTPUT_DATASET_NAME = "yobro4619/chat_subques"
    SAMPLES_PER_SPLIT = None  # Set to None to process all samples, or specify a number
    MODEL_NAME = "gemini-2.5-pro"  # You can change this to other Gemini models
    SEED = 42
    
    # Validate API keys
    if not GEMINI_API_KEYS or not all(key.strip() for key in GEMINI_API_KEYS):
        raise ValueError("Please provide valid Gemini API keys")
    
    print(f"Using {len(GEMINI_API_KEYS)} Gemini API keys")
    print(f"Using model: {MODEL_NAME}")
    
    # Initialize processor
    processor = VLMDatasetProcessor(
        gemini_api_keys=GEMINI_API_KEYS,
        model_name=MODEL_NAME,
        seed=SEED
    )
    
    # Process dataset
    processor.process_dataset(
        dataset_name=DATASET_NAME,
        samples_per_split=SAMPLES_PER_SPLIT,
        output_dataset_name=OUTPUT_DATASET_NAME,
        resume_from_checkpoints=True  # Set to False to start fresh
    )

if __name__ == "__main__":
    main()