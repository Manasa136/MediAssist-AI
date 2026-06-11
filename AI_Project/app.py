# app.py
from flask import Flask, render_template, request, redirect, url_for, session, jsonify
import json
from disease_model import predict_disease
from pathlib import Path

app = Flask(__name__)
app.secret_key = 'replace_with_a_random_secret_for_prod'  # change for production

# Load static data
with open('doctors.json', 'r', encoding='utf-8') as f:
    doctors_data = json.load(f)

with open('diseases.json', 'r', encoding='utf-8') as f:
    diseases_data = json.load(f)

with open('users.json', 'r', encoding='utf-8') as f:
    users = json.load(f)

@app.route('/')
def index():
    # if logged in go to dashboard
    if session.get('email'):
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/login', methods=['GET','POST'])
def login():
    if request.method == 'POST':
        data = request.form
        email = data.get('email')
        password = data.get('password')
        user = users.get(email)
        if user and user.get('password') == password:
            session['email'] = email
            session['name'] = user.get('name')
            session['role'] = user.get('role')
            return redirect(url_for('dashboard'))
        else:
            return render_template('login.html', error="Invalid credentials. Try student@example.com / student123")
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

@app.route('/dashboard')
def dashboard():
    if not session.get('email'):
        return redirect(url_for('login'))
    return render_template('dashboard.html', name=session.get('name'))

@app.route('/history')
def history():
    if not session.get('email'):
        return redirect(url_for('login'))

    import json, os
    if os.path.exists("history.json"):
        with open("history.json", "r") as f:
            entries = json.load(f)
    else:
        entries = []

    # Filter only the logged-in user's history
    user_entries = [e for e in entries if e["user"] == session.get("email")]

    return render_template("history.html", entries=user_entries, name=session.get("name"))


@app.route('/analyze', methods=['GET','POST'])
def analyze():
    if request.method == 'GET':
        if not session.get('email'):
            return redirect(url_for('login'))
        return render_template('analyze.html')

    # POST (via fetch or form)
    data = request.get_json() or request.form
    symptoms = data.get('symptoms')
    if not symptoms:
        return jsonify({'error': 'No symptoms provided'}), 400

    pred = predict_disease(symptoms)
    if pred is None:
        return jsonify({'error': 'Could not predict'}), 500

    disease_name = pred['disease']
    confidence = pred.get('confidence', 0.0)

    doctor_info = doctors_data.get(disease_name, {"name": "Not Found", "specialization": "", "contact": ""})
    disease_info = diseases_data.get(disease_name, {})

    # ------------------------------
    # SAVE HISTORY ENTRY
    # ------------------------------
    entry = {
        "user": session.get("email"),
        "symptoms": symptoms,
        "predicted_disease": disease_name,
        "confidence": confidence,
        "timestamp": __import__("datetime").datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    # Read existing history
    import json, os
    if os.path.exists("history.json"):
        with open("history.json", "r") as f:
            history = json.load(f)
    else:
        history = []

    # Append new entry
    history.append(entry)

    # Save back
    with open("history.json", "w") as f:
        json.dump(history, f, indent=4)

    # Response
    return jsonify({
        "disease": disease_name,
        "description": disease_info.get("description", ""),
        "symptoms_list": disease_info.get("symptoms", []),
        "doctor": doctor_info,
        "confidence": confidence
    })


if __name__ == '__main__':
    # ensure running from project root (so templates/static load correctly)
    app.run(debug=True)
