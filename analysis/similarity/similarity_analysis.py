"""
Question Similarity Analysis using Claude Sonnet 4.5 via AWS Bedrock

This script analyzes the semantic similarity between two questions (base_question and final_question_base)
for each image in the dataset using Claude Sonnet 4.5 model through AWS Bedrock.

HOW TO RUN:
-----------
1. Ensure AWS credentials are configured:
   - If using SSO: aws sso login --profile default
   - Verify credentials: aws sts get-caller-identity --profile default

2. Install required dependencies:
   pip install boto3 datasets pandas pillow tqdm

3. Run the script:
   python similarity_analysis.py

4. (Optional) To use a different AWS profile:
   python similarity_analysis.py --profile YOUR_PROFILE_NAME

The script will:
- Load the dataset: yobro4619/final_common_image_dataset
- Process each image sample
- Compare base_question and final_question_base using Claude
- Save results incrementally to similarity_results.json
- Resume from where it left off if interrupted

OUTPUT:
-------
similarity_results.json containing:
- id: Sample identifier
- base_question: The original base question
- final_question_base: The final base question variant
- similarity_score: Score from 1-5 (1=least similar, 5=exactly similar)
- similarity_response: Full response from Claude model
"""

import os
import json
import pandas as pd
from datasets import load_dataset
import boto3
from botocore.exceptions import ClientError
from PIL import Image
from tqdm import tqdm
import base64
from io import BytesIO
import time
import argparse


def initialize_bedrock_client(profile_name='default', region='us-east-1'):
    """Initialize AWS Bedrock client using AWS profile"""
    print("Initializing AWS Bedrock client...")
    print(f"Using profile: {profile_name}")
    print(f"Using region: {region}")

    try:
        # Create session with profile
        session = boto3.Session(
            profile_name=profile_name,
            region_name=region
        )

        # Create Bedrock Runtime client from the session
        client = session.client(service_name="bedrock-runtime")

        # Test the credentials by making a simple call
        sts = session.client('sts')
        identity = sts.get_caller_identity()
        print(f"✓ Successfully authenticated as: {identity['Arn']}")

        return client

    except Exception as e:
        print(f"\n❌ Failed to initialize AWS client: {e}")
        print("\nTroubleshooting steps:")
        print("1. Verify your profile exists: aws configure list-profiles")
        print("2. If using SSO, login first: aws sso login --profile default")
        print("3. Test credentials: aws sts get-caller-identity --profile default")
        raise


def image_to_base64(image):
    """Convert PIL image to base64 string"""
    if isinstance(image, Image.Image):
        buffered = BytesIO()
        # Convert RGBA to RGB if needed
        if image.mode == 'RGBA':
            rgb_image = Image.new('RGB', image.size, (255, 255, 255))
            rgb_image.paste(image, mask=image.split()[3] if len(image.split()) > 3 else None)
            image = rgb_image
        elif image.mode != 'RGB':
            image = image.convert('RGB')

        image.save(buffered, format="JPEG")
        img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
        return img_base64
    else:
        raise ValueError("Input must be a PIL Image object")


def create_similarity_prompt(question1, question2):
    """
    Create a detailed system prompt for similarity assessment.

    This prompt instructs Claude to evaluate the semantic similarity between two questions
    in the context of the provided image, considering:
    - Core intent and purpose of the questions
    - Semantic meaning and context
    - Information being requested
    - Visual elements being referenced
    """
    prompt = """You are an expert at analyzing the semantic similarity between questions in the context of visual question answering tasks.

Your task is to rate the similarity between two questions that are both related to the provided image. The similarity should reflect how closely the questions align in their intent, meaning, and the information they seek to extract from the image.

SIMILARITY RATING SCALE (1-5):
1 - Not Similar: The questions ask about entirely different aspects of the image with minimal or no overlap in meaning or intent. They may reference the same image but focus on completely different elements, concepts, or information.

2 - Slightly Similar: The questions have some thematic overlap or reference related aspects of the image, but diverge significantly in their core intent, focus, or the specific information they seek.

3 - Moderately Similar: The questions share noticeable similarities in intent and focus, addressing related aspects of the image. However, they differ in scope, specificity, or approach to the information being requested.

4 - Very Similar: The questions are closely aligned in meaning and purpose, asking for essentially the same information with only minor differences in phrasing, emphasis, or level of detail.

5 - Nearly Identical: The questions are semantically equivalent, asking for the same information in the same way. Any differences in wording are negligible and do not affect the core meaning or intent.

EVALUATION CRITERIA:
- Consider the SEMANTIC MEANING, not just word overlap
- Focus on what information each question is trying to extract from the image
- Consider the context of the visual elements being referenced
- Evaluate whether answering one question would essentially answer the other
- Look at the scope, specificity, and intent of each question

IMPORTANT INSTRUCTIONS:
- Output ONLY a single number from 1 to 5
- Do NOT provide any explanation, reasoning, or additional text
- Base your rating on the questions in relation to the provided image

Question 1: {question1}

Question 2: {question2}"""

    return prompt.format(question1=question1, question2=question2)


def parse_similarity_score(response_text):
    """Parse similarity score from model response (expects 1-5)"""
    import re

    # Look for a number between 1-5
    match = re.search(r'\b([1-5])\b', response_text.strip())
    if match:
        score = int(match.group())
        if 1 <= score <= 5:
            return score

    # If no clear score found, return None
    print(f"Warning: Could not parse similarity score from response: {response_text}")
    return None


def run_similarity_assessment(client, image, question1, question2, model_id="us.anthropic.claude-sonnet-4-5-20250929-v1:0"):
    """Run similarity assessment using Claude model through AWS Bedrock"""
    try:
        # Create the prompt
        prompt_text = create_similarity_prompt(question1, question2)

        # Convert image to base64
        image_base64 = image_to_base64(image)

        # Create conversation with image
        conversation = [
            {
                "role": "user",
                "content": [
                    {
                        "image": {
                            "format": "jpeg",
                            "source": {
                                "bytes": base64.b64decode(image_base64)
                            }
                        }
                    },
                    {
                        "text": prompt_text
                    }
                ]
            }
        ]

        # Send the message to the model
        response = client.converse(
            modelId=model_id,
            messages=conversation,
            inferenceConfig={
                "maxTokens": 512,
                "temperature": 0.1,  # Low temperature for more deterministic answers
            }
        )

        # Extract the response text
        response_text = response["output"]["message"]["content"][0]["text"]

        # Parse the similarity score
        similarity_score = parse_similarity_score(response_text)
        return similarity_score, response_text

    except ClientError as e:
        error_code = e.response.get('Error', {}).get('Code', 'Unknown')
        error_msg = str(e)

        if 'ExpiredToken' in error_code or 'ExpiredToken' in error_msg:
            print(f"ERROR: AWS session token expired while processing")
            raise e  # Re-raise to stop processing
        elif 'ThrottlingException' in error_code:
            print(f"WARNING: Rate limit reached, will return None for this assessment")
            return None, "[Rate limit reached]"
        else:
            print(f"ERROR: Can't invoke '{model_id}'. Reason: {e}")
            return None, "[Error occurred]"
    except Exception as e:
        print(f"ERROR in similarity assessment: {e}")
        return None, "[Error occurred]"


def load_existing_results(output_file):
    """Load existing results from JSON file if it exists"""
    if os.path.exists(output_file):
        try:
            with open(output_file, 'r') as f:
                existing_results = json.load(f)
            print(f"Loaded {len(existing_results)} existing results from {output_file}")
            return existing_results
        except:
            print(f"Could not load existing results, starting fresh")
            return []
    return []


def save_results_incremental(results, output_file):
    """Save results to JSON file (overwrites existing file)"""
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)


def assess_similarity(profile_name='default'):
    """Main function to assess similarity between questions for images"""
    output_file = "similarity_results.json"

    # Load existing similarity results
    similarity_results = load_existing_results(output_file)
    processed_ids = {r['id'] for r in similarity_results}

    # Load dataset
    print("Loading dataset: yobro4619/final_common_image_dataset...")
    try:
        dataset = load_dataset("yobro4619/final_common_image_dataset")
        df = pd.DataFrame(dataset['train'])
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("Make sure you have internet connection and the dataset name is correct.")
        raise

    print(f"Dataset loaded: {len(df)} total samples")

    # Filter out already processed samples
    if processed_ids:
        print(f"Skipping {len(processed_ids)} already processed samples")
        df = df[~df['id'].astype(str).isin(list(processed_ids))]

    print(f"Processing {len(df)} new samples for similarity assessment...")

    # Initialize Bedrock client with profile
    client = initialize_bedrock_client(profile_name=profile_name)
    model_id = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
    print(f"Using model: {model_id}")

    print("Starting similarity assessment with Claude...")
    print("="*80)

    # Process each sample
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Assessing similarity"):
        sample_id = None
        try:
            sample_id = str(row['id'])
            image = row['image']
            base_question = row['base_question']
            final_question_base = row['final_question_base']

            # Run similarity assessment
            similarity_score, similarity_response = run_similarity_assessment(
                client, image, base_question, final_question_base, model_id
            )
            time.sleep(1)  # Rate limiting to avoid throttling

            # Store results
            similarity_result = {
                'id': sample_id,
                'base_question': base_question,
                'final_question_base': final_question_base,
                'similarity_score': similarity_score,
                'similarity_response': similarity_response
            }

            similarity_results.append(similarity_result)

            # Save immediately after processing each sample
            save_results_incremental(similarity_results, output_file)

        except Exception as e:
            print(f"Error processing sample {sample_id}: {e}")
            print(f"Continuing with next sample. Results up to this point are saved.")
            continue

    print("="*80)
    print(f"\n✓ Final similarity results saved to {output_file}")
    print(f"✓ Processed {len(similarity_results)} samples total")

    return similarity_results


if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Assess question similarity using Claude Sonnet 4.5')
    parser.add_argument('--profile', type=str, default='default',
                        help='AWS profile name to use (default: default)')
    args = parser.parse_args()

    try:
        # Run similarity assessment
        results = assess_similarity(profile_name=args.profile)
    except ClientError as e:
        error_code = e.response.get('Error', {}).get('Code', 'Unknown')
        error_msg = str(e)

        if 'ExpiredToken' in error_code or 'ExpiredToken' in error_msg:
            print("\n❌ AWS session token has expired!")
            print(f"If using SSO, run: aws sso login --profile {args.profile}")
            print("Note: Your progress has been saved and will resume from where you left off.")
        elif 'UnrecognizedClient' in error_code or 'invalid' in error_msg.lower():
            print("\n❌ Invalid or expired security token!")
            print("Please check your AWS credentials.")
            print(f"If using SSO, run: aws sso login --profile {args.profile}")
        elif 'AccessDenied' in error_code or 'AccessDenied' in error_msg:
            print("\n❌ Access denied to AWS Bedrock!")
            print("Please ensure you have requested access to Claude models in AWS Bedrock console.")
        else:
            print(f"\n❌ AWS Client Error: {e}")
        exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        print("Note: Your progress has been saved and will resume from where you left off.")
        import traceback
        traceback.print_exc()
        exit(1)
