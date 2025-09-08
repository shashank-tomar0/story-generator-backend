import os
import openai
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import json

# Initialize FastAPI app
app = FastAPI()

# --- Pydantic Models for Request and Response ---

# This model defines the structure of the incoming request body.
# We expect a JSON object with a single key: "prompt".
class StoryRequest(BaseModel):
    prompt: str

# This model can be used for defining the response structure, though not strictly enforced on return.
class StoryResponse(BaseModel):
    story: list

# --- OpenAI API Client Initialization ---

# It's best practice to use environment variables for API keys.
# The client will automatically look for the OPENAI_API_KEY environment variable.
try:
    client = openai.OpenAI()
except openai.OpenAIError as e:
    # This will catch errors like the API key not being set.
    print(f"Error initializing OpenAI client: {e}")
    # In a real app, you'd handle this more gracefully.
    client = None

# --- Core Logic Functions ---

def generate_story_text(user_prompt: str) -> dict:
    """
    Generates a structured story from a user prompt using GPT-4.
    """
    if not client:
        raise HTTPException(status_code=500, detail="OpenAI client not initialized.")

    system_prompt = """
    You are an expert storyteller. Your task is to take a user's story idea and expand it into a cohesive narrative with exactly 4 parts:
    1. Introduction / Setting
    2. Conflict / Rising Action
    3. Climax
    4. Resolution

    Return the story ONLY as a valid JSON object. The JSON object should have a single root key "story" which is an array of 4 scene objects.
    Each scene object must contain two keys: "scene_title" and "narrative_text".

    Example Output Format:
    {
      "story": [
        { "scene_title": "The Discovery", "narrative_text": "..." },
        { "scene_title": "The Rising Shadow", "narrative_text": "..." },
        { "scene_title": "The Final Stand", "narrative_text": "..." },
        { "scene_title": "A New Dawn", "narrative_text": "..." }
      ]
    }
    """
    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo-preview",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            response_format={"type": "json_object"}, # Use JSON mode for reliable output
            temperature=0.7,
        )
        story_json = json.loads(response.choices[0].message.content)
        return story_json
    except Exception as e:
        print(f"Error generating story text: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to generate story text: {e}")


def generate_image(scene_text: str) -> str:
    """
    Generates an image for a given scene text using DALL-E 3.
    """
    if not client:
        raise HTTPException(status_code=500, detail="OpenAI client not initialized.")
        
    image_prompt = f"Digital art illustration of the following scene, capturing its mood and key elements: {scene_text}"
    
    try:
        response = client.images.generate(
            model="dall-e-3",
            prompt=image_prompt,
            size="1024x1024",
            quality="standard",
            n=1,
        )
        image_url = response.data[0].url
        return image_url
    except Exception as e:
        print(f"Error generating image: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to generate image: {e}")


# --- API Endpoint ---

@app.post("/generate_story", response_model=StoryResponse)
async def create_story(request: StoryRequest):
    """
    The main API endpoint. It receives a prompt, generates the story,
    generates an image for each scene, and returns the complete illustrated story.
    """
    print(f"Received story request for prompt: '{request.prompt}'")
    
    # 1. Generate the story text (structured as JSON)
    story_data = generate_story_text(request.prompt)
    
    # 2. For each scene, generate a corresponding image
    illustrated_story = []
    if "story" in story_data and isinstance(story_data["story"], list):
        for scene in story_data["story"]:
            print(f"Generating image for scene: {scene['scene_title']}...")
            image_url = generate_image(scene['narrative_text'])
            scene_with_image = {
                "title": scene["scene_title"],
                "text": scene["narrative_text"],
                "image_url": image_url
            }
            illustrated_story.append(scene_with_image)
            
    # 3. Return the final result
    return {"story": illustrated_story}

# To run this file, use the command in your terminal:
# uvicorn backend:app --reload