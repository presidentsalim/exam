# app.py — Main Flask Application for Render Deployment
# Q3 Part A: Image Labelling API using Google Cloud Vision

import os
import io
import json
from flask import Flask, request, jsonify, render_template_string
from google.cloud import vision
from google.oauth2 import service_account

app = Flask(__name__)

# ─── Authenticate Google Cloud Vision ───
def get_vision_client():
    """
    On Render: credentials stored as environment variable (JSON string)
    Locally:   credentials stored as .json file
    """
    creds_json = os.environ.get('GOOGLE_CREDENTIALS_JSON')
    if creds_json:
        creds_dict = json.loads(creds_json)
        credentials = service_account.Credentials.from_service_account_info(
            creds_dict,
            scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
        return vision.ImageAnnotatorClient(credentials=credentials)
    else:
        return vision.ImageAnnotatorClient()  # uses local key file


# ─── HTML UI ───
HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Image Labeller - Render Deploy</title>
    <style>
        body { font-family: Arial, sans-serif; background: #1a1a2e; color: #eee;
               display: flex; flex-direction: column; align-items: center; padding: 40px; }
        h1 { color: #e94560; }
        .box { background: rgba(255,255,255,0.05); border-radius: 12px;
               padding: 30px; width: 500px; }
        input[type=file] { margin: 15px 0; width: 100%; }
        button { background: #e94560; color: white; border: none;
                 padding: 12px 30px; border-radius: 8px; cursor: pointer; font-size: 1rem; }
        #result { margin-top: 20px; }
        .label { display: flex; justify-content: space-between;
                 padding: 8px 0; border-bottom: 1px solid #333; }
        .score { color: #f5a623; }
    </style>
</head>
<body>
    <h1>🔍 Image Labeller</h1>
    <p>Deployed on Render Cloud Platform</p>
    <div class="box">
        <input type="file" id="img" accept="image/*">
        <button onclick="analyse()">Analyse Image</button>
        <div id="result"></div>
    </div>
    <script>
        async function analyse() {
            const file = document.getElementById('img').files[0];
            if (!file) return alert('Please select an image');
            const fd = new FormData();
            fd.append('image', file);
            document.getElementById('result').innerHTML = '⏳ Analysing...';
            const res = await fetch('/analyse', { method: 'POST', body: fd });
            const data = await res.json();
            if (data.error) {
                document.getElementById('result').innerHTML = '❌ ' + data.error;
                return;
            }
            let html = '<h3>Labels Found:</h3>';
            data.labels.forEach(l => {
                html += `<div class="label"><span>${l.description}</span>
                         <span class="score">${l.score}%</span></div>`;
            });
            document.getElementById('result').innerHTML = html;
        }
    </script>
</body>
</html>
"""

# ─── Routes ───
@app.route('/')
def home():
    return render_template_string(HTML)

@app.route('/health')
def health():
    """Render health check endpoint"""
    return jsonify({'status': 'ok', 'message': 'Image Labeller is running'}), 200

@app.route('/analyse', methods=['POST'])
def analyse():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400
    try:
        image_bytes = request.files['image'].read()
        client = get_vision_client()
        image = vision.Image(content=image_bytes)
        response = client.label_detection(image=image)
        if response.error.message:
            return jsonify({'error': response.error.message}), 500
        labels = [
            {'description': l.description, 'score': round(l.score * 100, 2)}
            for l in response.label_annotations
        ]
        return jsonify({'labels': labels})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
