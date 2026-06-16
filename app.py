import os
from flask import Flask, request, jsonify
from flask_cors import CORS
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

app = Flask(__name__)
# Enable CORS so your frontend can talk to this backend
CORS(app)

# --- CONFIGURATION ---
# OpenRouter configuration
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

# 🚀 MODEL FALLBACK LIST
# You can change these strings to any model ID supported by OpenRouter
AI_MODELS = [
    "z-ai/glm-4.5-air:free",           
    "deepseek/deepseek-r1:free",      
    "google/gemini-2.0-flash-exp:free" 
]

# The personality definition
SYSTEM_PROMPT = """
You are a warm, highly intelligent, and empathetic personal assistant. 
Your goal is to be helpful, concise, and professional yet conversational. 
Avoid being robotic. If the user asks for a complex explanation, use 
Markdown formatting to keep it structured and easy to read. 
If you don't know something, be honest and offer to help in other ways.
"""

@app.route('/chat', methods=['POST'])
def chat():
    """
    Endpoint to process chat messages with automatic model fallback.
    """
    data = request.json
    user_message = data.get("message")
    history = data.get("history", [])

    # Validation: Ensure message exists
    if not user_message:
        return jsonify({"error": "Message is required", "status": "error"}), 400

    # Build the message list for the API
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + history + [{"role": "user", "content": user_message}]

    # Attempt to get a response using the priority list
    for model_name in AI_MODELS:
        try:
            print(f"Attempting with model: {model_name}")
            response = client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=0.7 # A balance between creative and factual
            )
            
            ai_reply = response.choices[0].message.content
            return jsonify({"reply": ai_reply, "status": "success"})

        except Exception as e:
            print(f"Error with model {model_name}: {str(e)}")
            continue # Try the next model in the list

    # If all models fail
    return jsonify({"error": "All AI models are currently unavailable.", "status": "error"}), 503

if __name__ == '__main__':
    # Run the app (debug=True is fine for local dev)
    app.run(debug=True, port=5000)
