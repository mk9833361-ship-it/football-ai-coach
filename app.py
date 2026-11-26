import os, tempfile, base64
from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv
from openai import OpenAI
import cv2

load_dotenv()
app = Flask(__name__)
CORS(app)
client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
MODEL = os.getenv('OPENAI_MODEL', 'gpt-4o-mini')

@app.get('/health')
def health():
    return jsonify({'ok': True, 'message': 'Football AI backend is running'})

@app.post('/analyze')
def analyze():
    if not os.getenv('OPENAI_API_KEY'):
        return jsonify({'error': 'Backend API key is not configured. Set OPENAI_API_KEY in backend/.env'}), 503
    video = request.files.get('video')
    skill = request.form.get('skill', 'general ball technique')
    if not video:
        return jsonify({'error': 'Please upload a video.'}), 400
    with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as tmp:
        video.save(tmp.name); video_path = tmp.name
    frames = []
    cap = cv2.VideoCapture(video_path)
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if count <= 0:
            return jsonify({'error': 'Could not read this video. Try MP4.'}), 400
        # Sample up to 6 evenly spaced frames; don't pretend this is full motion tracking.
        positions = sorted(set([int(count*i/5) for i in range(6)]))
        for pos in positions:
            cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
            ok, frame = cap.read()
            if ok:
                frame = cv2.resize(frame, (640, 360))
                ok, jpg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok: frames.append(base64.b64encode(jpg.tobytes()).decode('utf-8'))
    finally:
        cap.release()
        try: os.unlink(video_path)
        except OSError: pass
    if not frames:
        return jsonify({'error': 'No usable frames found in video.'}), 400
    content = [{'type':'text','text':f"Review this football skill clip. Skill: {skill}. Frames are samples, not continuous motion. Give concise, evidence-based coaching feedback in Arabic: what is visibly observable, 2 strengths, at most 3 improvement points, and 2 safe practice drills. Do not score body shape, weight, appearance, or make claims not visible in sampled frames. If technique cannot be judged, say so. Recommend adult/coach supervision for strenuous drills and stop if pain, dizziness, or unusual discomfort."}]
    content += [{'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+f}} for f in frames]
    try:
        response = client.chat.completions.create(model=MODEL, messages=[{'role':'user','content':content}], max_tokens=700)
        result = response.choices[0].message.content or 'No feedback returned.'
        return jsonify({'feedback': result, 'frames_reviewed': len(frames), 'model': MODEL})
    except Exception as e:
        return jsonify({'error': 'AI analysis failed. Check backend configuration and try again.', 'detail': str(e)}), 502

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=False)
