from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
from chatbot_model import ChatNet
from nltk_utils import bag_of_words, tokenize
import json
import random

# Load intents
with open("intents.json", "r", encoding='utf-8') as json_data:
    intents = json.load(json_data)

# Load model data
FILE = "chatbot_model.pth"
data = torch.load(FILE)

input_size = data["input_size"]
hidden_size = data["hidden_size"]
output_size = data["output_size"]
all_words = data["all_words"]
tags = data["tags"]
model_state = data["model_state"]

# Init model
model = ChatNet(input_size, hidden_size, output_size)
model.load_state_dict(model_state)
model.eval()

# Flask setup
app = Flask(__name__)
CORS(app)

@app.route("/chat", methods=["POST"])
def chat():
    data_req = request.get_json()
    sentence = data_req.get("message")
    if not sentence:
        return jsonify({"error": "No message received."}), 400

    sentence_tokens = tokenize(sentence)
    X = bag_of_words(sentence_tokens, all_words)
    X = torch.tensor(X, dtype=torch.float32).unsqueeze(0)

    output = model(X)
    _, predicted = torch.max(output, dim=1)
    tag = tags[predicted.item()]

    # Confidence threshold
    probs = torch.softmax(output, dim=1)
    prob = probs[0][predicted.item()]

    if prob.item() > 0.75:
        for intent in intents["intents"]:
            if tag == intent["tag"]:
                return jsonify({"response": random.choice(intent["responses"])})
    else:
        return jsonify({"response": "Maaf, saya tidak mengerti maksud Anda. Bisa diulangi?"})

if __name__ == "__main__":
    app.run(debug=True)
