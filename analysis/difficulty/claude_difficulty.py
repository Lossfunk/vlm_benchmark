import os
import json
import pandas as pd
from datasets import load_dataset
import numpy as np
import boto3
from botocore.exceptions import ClientError
from PIL import Image
from tqdm import tqdm
import re
from collections import defaultdict
import base64
from io import BytesIO
import time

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

def create_difficulty_prompt(question, correct_answer):
    """Create difficulty assessment prompt for Claude"""
    prompt = f"""Please rate the difficulty of the following visual question for the model to answer correctly, given the associated image.
The difficulty reflects how likely the model is to make mistakes, misinterpret the image or question, or fail to produce a complete and correct response.

There are five levels of question difficulty:
1 - Very Easy: The question is visually and linguistically simple; the model is almost certain to answer it correctly.
2 - Easy: The question is generally easy, though minor visual or linguistic misunderstandings are possible.
3 - Moderate: The model may partially struggle with the visual reasoning or question understanding, with some risk of errors or omissions.
4 - Hard: The question requires complex visual reasoning, fine-grained perception, or multi-step inference; the model is likely to make noticeable errors.
5 - Very Hard: The question is highly challenging visually or conceptually, and the model is very likely to answer it incorrectly or with significant flaws.

Only output the score (a number), do not give any explanation.
Do not penalize for brevity or incomplete answers unless they indicate misunderstanding or visual misinterpretation.
Use the correct answer as the reference for evaluation.

[question begin]
{question}
[question end]
Correct Answer: {correct_answer}"""
    return prompt

def parse_difficulty_score(response_text):
    """Parse difficulty score from model response"""
    # Look for a single digit between 1-5
    match = re.search(r'\b[1-5]\b', response_text.strip())
    if match:
        return int(match.group())
    else:
        # If no clear score found, return None
        print(f"Warning: Could not parse difficulty score from response: {response_text}")
        return None

def run_difficulty_assessment(client, image, question, correct_answer, model_id="us.anthropic.claude-sonnet-4-5-20250929-v1:0"):
    """Run difficulty assessment using Claude model through AWS Bedrock"""
    try:
        # Create the prompt
        prompt_text = create_difficulty_prompt(question, correct_answer)
        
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
                "maxTokens": 1024,
                "temperature": 0.1,  # Low temperature for more deterministic answers
            }
        )
        
        # Extract the response text
        response_text = response["output"]["message"]["content"][0]["text"]
        
        # Parse the difficulty score
        difficulty_score = parse_difficulty_score(response_text)
        return difficulty_score, response_text
        
    except ClientError as e:
        error_code = e.response.get('Error', {}).get('Code', 'Unknown')
        error_msg = str(e)
        
        if 'ExpiredToken' in error_code or 'ExpiredToken' in error_msg:
            print(f"ERROR: AWS session token expired while processing question")
            raise e  # Re-raise to stop processing
        elif 'ThrottlingException' in error_code:
            print(f"WARNING: Rate limit reached, will return None for this assessment")
            return None, "[Rate limit reached]"
        else:
            print(f"ERROR: Can't invoke '{model_id}'. Reason: {e}")
            return None, "[Error occurred]"
    except Exception as e:
        print(f"ERROR in difficulty assessment: {e}")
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



def assess_difficulty(profile_name='default'):
    """Main function to assess difficulty for VQA questions"""
    output_file = "claude_difficulty.json"
    
    # Load existing difficulty results
    difficulty_results = load_existing_results(output_file)
    processed_ids = {r['id'] for r in difficulty_results}
    
    # Load dataset directly
    print("Loading dataset...")
    dataset = load_dataset("yobro4619/image_analysis_all_fields")
    df = pd.DataFrame(dataset['train'])
    
    # Filter out already processed samples
    if processed_ids:
        print(f"Skipping {len(processed_ids)} already processed samples")
        df = df[~df['id'].astype(str).isin(list(processed_ids))]
    
    print(f"Processing {len(df)} new samples for difficulty assessment...")
    
    # Initialize Bedrock client with profile
    client = initialize_bedrock_client(profile_name=profile_name)
    model_id = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
    print(f"Using model: {model_id}")
    
    print("Starting difficulty assessment with Claude...")
    print("="*80)
    
    # Process each sample
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Assessing difficulty"):
        sample_id = None
        try:
            sample_id = str(row['id'])
            dataset_name = row['dataset_name']
            image = row['image']
            base_question = row['base_question']
            base_answer = str(row['base_answer'])
            final_question = row['final_question']
            final_answer = str(row['final_ans'])
            
            # print(f"\nProcessing sample {sample_id} - {dataset_name}")
            
            # Assess difficulty for base question
            # print("  Assessing difficulty for base question...")
            base_difficulty_score, base_difficulty_response = run_difficulty_assessment(
                client, image, base_question, base_answer, model_id
            )
            time.sleep(1)  # Rate limiting
            
            # Assess difficulty for final question
            # print("  Assessing difficulty for final question...")
            final_difficulty_score, final_difficulty_response = run_difficulty_assessment(
                client, image, final_question, final_answer, model_id
            )
            time.sleep(1)  # Rate limiting
            
            # Store results
            difficulty_result = {
                'id': sample_id,
                'dataset_name': dataset_name,
                'base_question': base_question,
                'base_answer': base_answer,
                'base_difficulty_score': base_difficulty_score,
                'base_difficulty_response': base_difficulty_response,
                'final_question': final_question,
                'final_answer': final_answer,
                'final_difficulty_score': final_difficulty_score,
                'final_difficulty_response': final_difficulty_response
            }
            
            difficulty_results.append(difficulty_result)
            
            # Save immediately after processing each sample
            save_results_incremental(difficulty_results, output_file)
            # print(f"  ✓ Sample processed and saved ({len(difficulty_results)} total samples)")
                
        except Exception as e:
            print(f"Error processing sample {sample_id}: {e}")
            print(f"Continuing with next sample. Results up to this point are saved.")
            continue
    
    print("="*80)
    print(f"\n✓ Final difficulty results saved to {output_file}")
    print(f"✓ Processed {len(difficulty_results)} samples total")
    
    return difficulty_results

if __name__ == "__main__":
    try:
        # You can change the profile name here if needed
        results = assess_difficulty(profile_name='default')
    except ClientError as e:
        error_code = e.response.get('Error', {}).get('Code', 'Unknown')
        error_msg = str(e)
        
        if 'ExpiredToken' in error_code or 'ExpiredToken' in error_msg:
            print("\n❌ AWS session token has expired!")
            print("If using SSO, run: aws sso login --profile default")
            print("Note: Your progress has been saved and will resume from where you left off.")
        elif 'UnrecognizedClient' in error_code or 'invalid' in error_msg.lower():
            print("\n❌ Invalid or expired security token!")
            print("Please check your AWS credentials.")
            print("If using SSO, run: aws sso login --profile default")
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