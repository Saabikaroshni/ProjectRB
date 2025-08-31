# This is the backend server for the AI Resume Feedback application.
# It uses Flask to create a web server that handles API calls to the Gemini model.

from flask import Flask, request, jsonify
import requests
import time
import json
import os

app = Flask(__name__)

# IMPORTANT: Replace with your actual Gemini API key.
# You can get a key from https://aistudio.google.com/app/apikey
API_KEY = "YOUR_API_KEY_HERE"
API_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-preview-05-20:generateContent"

# Function to handle exponential backoff for API calls
def fetch_with_exponential_backoff(url, payload, retries=3, delay=1000):
    """
    Fetches data from a URL with exponential backoff on failure.
    
    Args:
        url (str): The API endpoint URL.
        payload (dict): The request payload.
        retries (int): Number of retries.
        delay (int): Initial delay in milliseconds.
    
    Returns:
        requests.Response: The API response object.
    
    Raises:
        Exception: If the request fails after all retries.
    """
    try:
        response = requests.post(url, headers={'Content-Type': 'application/json'}, json=payload)
        response.raise_for_status()  # Raise HTTPError for bad responses (4xx or 5xx)
        return response
    except requests.exceptions.HTTPError as err:
        if err.response.status_code == 429 and retries > 0:
            print(f"Rate limited. Retrying in {delay}ms...")
            time.sleep(delay / 1000)
            return fetch_with_exponential_backoff(url, payload, retries - 1, delay * 2)
        else:
            raise err
    except requests.exceptions.RequestException as err:
        if retries > 0:
            print(f"Request failed. Retrying in {delay}ms...")
            time.sleep(delay / 1000)
            return fetch_with_exponential_backoff(url, payload, retries - 1, delay * 2)
        else:
            raise err

@app.route('/feedback', methods=['POST'])
def get_resume_feedback():
    """
    Endpoint to receive resume text and job role,
    call the Gemini API, and return structured feedback.
    """
    if not API_KEY or API_KEY == "YOUR_API_KEY_HERE":
        return jsonify({"error": "API key not configured."}), 500

    data = request.json
    resume_text = data.get('resumeText', '')
    job_role = data.get('jobRole', 'a general job role')

    if not resume_text:
        return jsonify({"error": "Resume text is required."}), 400

    # System prompt for the Gemini model to ensure a very short summary
    system_prompt = f"""
    You are a world-class career counselor and resume expert. Your task is to provide constructive feedback on a user's resume, tailored to the job role of '{job_role}'.
    
    You must respond with a JSON object. The object should have the following properties:
    1. 'overallSummary': A very brief, one-sentence summary of the resume's key strengths and weaknesses.
    2. 'formattingSuggestions': An array of strings, each containing a specific suggestion for formatting improvements (e.g., consistency, font usage, spacing).
    3. 'bulletPointImprovements': An array of strings, each representing a rewritten, more impactful bullet point from the original resume. Focus on using strong action verbs, quantifying achievements with numbers, and relating them to the target job role.
    
    Ensure the JSON is well-formed and contains only the specified keys. Do not include any other text in the response.
    """

    user_query = f"Analyze the following resume:\n\n{resume_text}\n\nProvide feedback and improvements for a '{job_role}' role."

    payload = {
        "contents": [{"parts": [{"text": user_query}]}],
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {
                    "overallSummary": {"type": "STRING"},
                    "formattingSuggestions": {
                        "type": "ARRAY",
                        "items": {"type": "STRING"}
                    },
                    "bulletPointImprovements": {
                        "type": "ARRAY",
                        "items": {"type": "STRING"}
                    }
                }
            }
        }
    }

    try:
        response = fetch_with_exponential_backoff(f"{API_URL}?key={API_KEY}", payload)
        
        # Parse the JSON string from the model's response
        result = response.json()
        json_string = result.get('candidates', [{}])[0].get('content', {}).get('parts', [{}])[0].get('text', '{}')
        
        # The model's response might need cleaning up, especially if it includes markdown
        clean_json_string = json_string.strip('`').replace('json', '').strip()
        
        feedback = json.loads(clean_json_string)
        return jsonify(feedback)
    except Exception as e:
        print(f"An error occurred: {e}")
        return jsonify({"error": "Failed to get feedback from AI model."}), 500

@app.route('/chat', methods=['POST'])
def chat():
    """
    Endpoint for the career guidance chatbot.
    It receives chat history and sends it to the Gemini API.
    """
    if not API_KEY or API_KEY == "YOUR_API_KEY_HERE":
        return jsonify({"error": "API key not configured."}), 500

    data = request.json
    chat_history = data.get('chatHistory', [])

    # We need to maintain the system instruction on every call for stateless APIs.
    system_instruction = "You are a friendly and knowledgeable career guidance chatbot. Provide helpful, conversational advice based on user queries."
    
    payload = {
        "contents": chat_history,
        "systemInstruction": {"parts": [{"text": system_instruction}]}
    }

    try:
        response = fetch_with_exponential_backoff(f"{API_URL}?key={API_KEY}", payload)
        result = response.json()
        ai_response_text = result.get('candidates', [{}])[0].get('content', {}).get('parts', [{}])[0].get('text', '')
        return jsonify({"response": ai_response_text})
    except Exception as e:
        print(f"An error occurred: {e}")
        return jsonify({"error": "Failed to get chat response from AI model."}), 500

if __name__ == '__main__':
    # To run this, you will need to install Flask and requests:
    # pip install Flask requests
    app.run(debug=True)
cd 