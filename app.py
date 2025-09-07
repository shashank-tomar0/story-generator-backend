import os
from flask import Flask, request, jsonify
from openai import OpenAI
from dotenv import load_dotenv
from flask_cors import CORS

# Load environment variables (your API key)
load_dotenv()

# Initialize Flask app and CORS
app = Flask(__name__)
# CORS is crucial to allow your frontend to talk to your backend
CORS(app) 

# Initialize the OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# The main endpoint for story generation
@app.route('/generate-story', methods=['POST'])
def generate_story():
    # 1. Get the user's idea from the incoming request
    data = request.json
    story_idea = data.get('prompt')
    genre = data.get('genre', 'fantasy') # Default to fantasy if not provided

    if not story_idea:
        return jsonify({"error": "Prompt is required"}), 400

    try:
        # 2. Generate the story text using GPT
        # This is a key step: We ask the AI to structure the output for us!
        story_prompt = f"""
        Generate a short, three-part story based on this idea: "{story_idea}".
        The genre should be {genre}.
        Each part should be a single paragraph.
        At the end of each part, write a short, simple visual description for an image on a new line, starting with "IMAGE:".

        Here is the required format:
        PART 1: [Text of the first part of the story]
        IMAGE: [Visual description for the first part]

        PART 2: [Text of the second part of the story]
        IMAGE: [Visual description for the second part]

        PART 3: [Text of the third part of the story]
        IMAGE: [Visual description for the third part]
        """

        response = client.chat.completions.create(
            model="gpt-3.5-turbo", # Use "gpt-4" for higher quality if you have access
            messages=[{"role": "user", "content": story_prompt}],
            temperature=0.7,
        )

        generated_text = response.choices[0].message.content

        # 3. Parse the structured text from the AI
        story_parts = []
        # Split the text by "PART " to separate the sections
        parts = generated_text.strip().split('PART ')[1:] 

        for part in parts:
            # Separate the story text from the image prompt
            text_and_image_prompt = part.split('IMAGE:')
            story_text = text_and_image_prompt[0].strip().split(':', 1)[1].strip()
            image_description = text_and_image_prompt[1].strip()
            
            # Add an art style to the image prompt for better results
            full_image_prompt = f"{image_description}, digital art style"

            # 4. Generate an image for each part using DALL-E
            image_response = client.images.generate(
                model="dall-e-3",
                prompt=full_image_prompt,
                n=1,
                size="1024x1024",
                quality="standard"
            )
            image_url = image_response.data[0].url

            story_parts.append({
                "text": story_text,
                "image_url": image_url
            })
        
        # 5. Send the final result back to the frontend
        return jsonify({"story": story_parts})

    except Exception as e:
        print(f"An error occurred: {e}")
        return jsonify({"error": "Failed to generate story"}), 500

# To run the backend
if __name__ == '__main__':
    app.run(port=5001, debug=True)
