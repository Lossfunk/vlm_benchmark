"""
New Subquestions Similarity Analysis using Claude Sonnet 4.5 via AWS Bedrock

This script analyzes the semantic similarity between a collection of new_subquestions
and the final_question_chat for each image in the dataset using Claude Sonnet 4.5
model through AWS Bedrock.

HOW TO RUN:
-----------
1. Ensure AWS credentials are configured:
   - If using SSO: aws sso login --profile default
   - Verify credentials: aws sts get-caller-identity --profile default

2. Install required dependencies:
   pip install boto3 datasets pandas pillow tqdm

3. Run the script:
   python new_subquestions_similarity_analysis.py

4. (Optional) To use a different AWS profile:
   python new_subquestions_similarity_analysis.py --profile YOUR_PROFILE_NAME

The script will:
- Load the dataset: yobro4619/final_common_image_dataset
- For each sample, extract the new_subquestions
- Compare the collective set of new_subquestions with final_question_chat using Claude
- Save results incrementally to new_subquestions_similarity_results.json
- Resume from where it left off if interrupted

OUTPUT:
-------
new_subquestions_similarity_results.json containing:
- id: Sample identifier
- new_subquestions: List of the new sub-questions (questions only, without answers)
- final_question_chat: The final chat-based question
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


def extract_questions_from_new_subquestions(new_subquestions_data):
    """Extract only the questions from new_subquestions data

    Args:
        new_subquestions_data: Can be a list of dicts, a dict with questions/answers, or a string

    Returns:
        List of question strings
    """
    import ast

    try:
        # If it's a string, try to parse it
        if isinstance(new_subquestions_data, str):
            # First try JSON parsing (for double-quoted strings)
            try:
                new_subquestions_data = json.loads(new_subquestions_data)
            except json.JSONDecodeError:
                # If JSON fails, try ast.literal_eval (for Python literals with single quotes)
                # The new_subquestions field has proper commas, but uses single quotes
                try:
                    new_subquestions_data = ast.literal_eval(new_subquestions_data)
                except (ValueError, SyntaxError):
                    # If both fail, return empty list
                    return []

        # Handle list of dictionaries (e.g., [{"question": "...", "answer": "..."}, ...])
        if isinstance(new_subquestions_data, list):
            questions = []
            for item in new_subquestions_data:
                if isinstance(item, dict):
                    # Try different possible key names
                    question = item.get('question', item.get('q', item.get('Question', '')))
                    if question:
                        questions.append(question)
                elif isinstance(item, str):
                    # If it's just a string, add it
                    questions.append(item)
            return questions

        # Handle dictionary (e.g., {"questions": [...], "answers": [...]})
        elif isinstance(new_subquestions_data, dict):
            questions = new_subquestions_data.get('questions', new_subquestions_data.get('question', []))

            # Ensure it's a list
            if not isinstance(questions, list):
                questions = [questions] if questions else []

            return [q for q in questions if q]  # Filter out empty strings

        # If it's some other type, return empty list
        else:
            return []

    except Exception as e:
        print(f"Warning: Error extracting questions from new_subquestions: {e}")
        return []


def create_new_subquestions_similarity_prompt(new_subquestions_list, final_question_chat):
    """
    Create a detailed system prompt for similarity assessment between new_subquestions and final_question_chat.

    This prompt instructs Claude to evaluate how well a collection of new subquestions collectively
    relates to or covers the intent of a final chat-based question.
    """
    # Format the new_subquestions as a numbered list
    new_subquestions_formatted = "\n".join([f"{i+1}. {q}" for i, q in enumerate(new_subquestions_list)])

    prompt = f"""You are an expert at analyzing the semantic relationship between sets of questions in the context of visual question answering tasks.

Your task is to rate how similar or related a collection of NEW SUB-QUESTIONS is to a single FINAL CHAT QUESTION, both in the context of the provided image. The similarity should reflect how well the new sub-questions collectively cover, relate to, or support the intent and information needs of the final chat question.

SIMILARITY RATING SCALE (1-5):
1 - Not Similar: The new sub-questions have minimal or no connection to the final chat question's intent or focus. They address completely different aspects of the image with no meaningful overlap.

2 - Slightly Similar: The new sub-questions have some thematic connection or touch on related topics, but diverge significantly from the final chat question's core intent. Most sub-questions don't meaningfully support answering the final chat question.

3 - Moderately Similar: The new sub-questions partially address or relate to aspects covered by the final chat question. There is noticeable alignment in focus and intent, but also clear differences in scope, specificity, or the information being sought.

4 - Very Similar: The new sub-questions collectively cover most aspects of the final chat question with strong alignment. Answering the sub-questions would substantially help in answering the final chat question, with only minor differences in emphasis or detail.

5 - Nearly Identical: The new sub-questions comprehensively and precisely address exactly what the final chat question asks. They collectively break down or elaborate on the final chat question in a way that is semantically equivalent.

EVALUATION CRITERIA:
- Consider whether the new sub-questions COLLECTIVELY (as a set) relate to the final chat question
- Evaluate if answering the new sub-questions would help answer or inform the final chat question
- Consider whether the new sub-questions break down, support, or elaborate on the final chat question's intent
- Look at semantic overlap, shared focus areas, and common information needs
- Assess whether the new sub-questions and final chat question are investigating the same aspects of the image
- Consider the scope and granularity: sub-questions may be more specific while the final chat question may be broader
- Note that the final chat question may have a conversational tone, so focus on the underlying intent

IMPORTANT INSTRUCTIONS:
- Output ONLY a single number from 1 to 5
- Do NOT provide any explanation, reasoning, or additional text
- Base your rating on how the collection of new sub-questions relates to the final chat question in the context of the provided image

NEW SUB-QUESTIONS (Collection of {len(new_subquestions_list)} questions):
{new_subquestions_formatted}

FINAL CHAT QUESTION:
{final_question_chat}"""

    return prompt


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


def run_new_subquestions_similarity_assessment(client, image, new_subquestions_list, final_question_chat, model_id="us.anthropic.claude-sonnet-4-5-20250929-v1:0"):
    """Run similarity assessment between new_subquestions and final_question_chat using Claude model through AWS Bedrock"""
    try:
        # Create the prompt
        prompt_text = create_new_subquestions_similarity_prompt(new_subquestions_list, final_question_chat)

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


def assess_new_subquestions_similarity(profile_name='default'):
    """Main function to assess similarity between new_subquestions and final_question_chat"""
    output_file = "new_subquestions_similarity_results.json"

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

    print(f"Processing {len(df)} new samples for new_subquestions similarity assessment...")

    # Initialize Bedrock client with profile
    client = initialize_bedrock_client(profile_name=profile_name)
    model_id = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
    print(f"Using model: {model_id}")

    print("Starting new_subquestions similarity assessment with Claude...")
    print("="*80)

    # Process each sample
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Assessing new_subquestions similarity"):
        sample_id = None
        try:
            sample_id = str(row['id'])
            image = row['image']
            new_subquestions_data = row['new_subquestions']
            final_question_chat = row['final_question_chat']

            # Extract only the questions from new_subquestions
            new_subquestions_list = extract_questions_from_new_subquestions(new_subquestions_data)

            # Validate that we have questions to compare
            if not new_subquestions_list:
                print(f"Warning: No new_subquestions found for sample {sample_id}, skipping...")
                continue

            if not final_question_chat or pd.isna(final_question_chat):
                print(f"Warning: No final_question_chat found for sample {sample_id}, skipping...")
                continue

            # Run similarity assessment
            similarity_score, similarity_response = run_new_subquestions_similarity_assessment(
                client, image, new_subquestions_list, final_question_chat, model_id
            )
            time.sleep(1)  # Rate limiting to avoid throttling

            # Store results
            similarity_result = {
                'id': sample_id,
                'new_subquestions': new_subquestions_list,  # Store the list of questions
                'new_subquestions_count': len(new_subquestions_list),
                'final_question_chat': final_question_chat,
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
    print(f"\n✓ Final new_subquestions similarity results saved to {output_file}")
    print(f"✓ Processed {len(similarity_results)} samples total")

    # Print some statistics
    valid_scores = [r['similarity_score'] for r in similarity_results if r['similarity_score'] is not None]
    if valid_scores:
        avg_score = sum(valid_scores) / len(valid_scores)
        print(f"✓ Average similarity score: {avg_score:.2f}")
        print(f"✓ Min score: {min(valid_scores)}, Max score: {max(valid_scores)}")

    return similarity_results


if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Assess similarity between new_subquestions and final_question_chat using Claude Sonnet 4.5')
    parser.add_argument('--profile', type=str, default='default',
                        help='AWS profile name to use (default: default)')
    args = parser.parse_args()

    try:
        # Run new_subquestions similarity assessment
        results = assess_new_subquestions_similarity(profile_name=args.profile)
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
