from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
import sqlite3
import os
from database import get_db_connection, init_db
from werkzeug.utils import secure_filename
import json
from model_utils import train_models_v2, load_and_predict
from datetime import datetime

app = Flask(__name__)
app.secret_key = 'your_secret_key' # Change this in production

# Configurations
UPLOAD_FOLDER = 'uploads'
MODEL_FOLDER = 'models'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MODEL_FOLDER'] = MODEL_FOLDER

# Ensure directories exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(MODEL_FOLDER, exist_ok=True)

# Initialize DB on start
init_db()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        
        conn = get_db_connection()
        user = conn.execute('SELECT * FROM users WHERE email = ? AND password = ?', (email, password)).fetchone()
        conn.close()
        
        if user:
            session['user_id'] = user['id']
            session['role'] = user['role']
            session['name'] = user['name']
            
            if user['role'] == 'admin':
                return redirect(url_for('admin_dashboard'))
            else:
                return redirect(url_for('user_dashboard'))
        else:
            flash('Invalid email or password')
            
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name = request.form['name']
        email = request.form['email']
        password = request.form['password']
        phone = request.form['phone']
        address = request.form['address']
        
        conn = get_db_connection()
        try:
            conn.execute('INSERT INTO users (name, email, password, phone, address, role) VALUES (?, ?, ?, ?, ?, ?)',
                         (name, email, password, phone, address, 'user'))
            conn.commit()
            flash('Registration successful! Please login.')
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash('Email already exists.')
        finally:
            conn.close()
            
    return render_template('register.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

# --- Admin Routes ---
@app.route('/admin/dashboard')
def admin_dashboard():
    if 'role' not in session or session['role'] != 'admin':
        return redirect(url_for('login'))
    return render_template('admin_dashboard.html')

@app.route('/admin/upload', methods=['GET', 'POST'])
def admin_upload():
    if 'role' not in session or session['role'] != 'admin':
        return redirect(url_for('login'))
        
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file part')
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            flash('No selected file')
            return redirect(request.url)
        if file and file.filename.endswith('.csv'):
            filename = secure_filename(file.filename)
            file.save(os.path.join(app.config['UPLOAD_FOLDER'], filename))
            
            conn = get_db_connection()
            conn.execute('INSERT INTO datasets (filename) VALUES (?)', (filename,))
            conn.commit()
            conn.close()
            
            flash('File uploaded successfully')
            return redirect(url_for('admin_upload'))
        else:
             flash('Invalid file type. Please upload a CSV.')

    conn = get_db_connection()
    datasets = conn.execute('SELECT * FROM datasets ORDER BY upload_date DESC').fetchall()
    conn.close()
    return render_template('upload.html', datasets=datasets)

@app.route('/admin/train', methods=['GET', 'POST'])
def admin_train():
    if 'role' not in session or session['role'] != 'admin':
        return redirect(url_for('login'))

    conn = get_db_connection()
    datasets = conn.execute('SELECT * FROM datasets').fetchall()
    conn.close()

    if request.method == 'POST':
        dataset_id = request.form['dataset_id']
        algorithm = request.form['algorithm'] # Currently supporting ALL or specific
        
        # Get dataset filename
        conn = get_db_connection()
        ds = conn.execute('SELECT filename FROM datasets WHERE id = ?', (dataset_id,)).fetchone()
        
        if ds:
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], ds['filename'])
            
            try:
                # Train models
                # For now, train_models_v2 trains ALL and returns results for all
                # If specific algorithm is selected, we could filter, but training all is safer for persistence
                results = train_models_v2(filepath)
                
                # Save results to DB
                for res in results:
                    # Save Model Record
                    cursor = conn.execute('''
                        INSERT INTO models (algorithm_name, model_path, accuracy, precision, recall, f1_score)
                        VALUES (?, ?, ?, ?, ?, ?)
                    ''', (res['algorithm_name'], res['model_path'], res['accuracy'], res['precision'], res['recall'], res['f1_score']))
                    model_id = cursor.lastrowid
                    
                    # Save Detailed Results
                    conn.execute('''
                        INSERT INTO training_results (model_id, algorithm_name, accuracy, precision, recall, f1_score, confusion_matrix)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                    ''', (model_id, res['algorithm_name'], res['accuracy'], res['precision'], res['recall'], res['f1_score'], res['confusion_matrix']))
                
                conn.commit()
                flash('Training completed successfully!')
                return redirect(url_for('admin_results'))
                
            except Exception as e:
                flash(f'Error during training: {str(e)}')
        else:
            flash('Dataset not found.')
        
        conn.close()

    return render_template('train.html', datasets=datasets)

@app.route('/admin/results')
def admin_results():
    if 'role' not in session or session['role'] != 'admin':
        return redirect(url_for('login'))
        
    conn = get_db_connection()
    results = conn.execute('SELECT * FROM models ORDER BY id DESC').fetchall()
    conn.close()
    return render_template('results.html', results=results)

# --- User Routes ---
@app.route('/user/dashboard')
def user_dashboard():
    if 'role' not in session or session['role'] != 'user':
        return redirect(url_for('login'))
    return render_template('user_dashboard.html')

@app.route('/user/profile')
def user_profile():
    if 'role' not in session or session['role'] != 'user':
        return redirect(url_for('login'))
        
    conn = get_db_connection()
    user = conn.execute('SELECT * FROM users WHERE id = ?', (session['user_id'],)).fetchone()
    conn.close()
    return render_template('profile.html', user=user)

@app.route('/user/predict', methods=['GET', 'POST'])
def user_predict():
    if 'role' not in session or session['role'] != 'user':
        return redirect(url_for('login'))
        
    if request.method == 'POST':
        # Collect all form data
        input_data = request.form.to_dict()
        
        try:
            prediction = load_and_predict(input_data)
            
            # Log to DB
            conn = get_db_connection()
            conn.execute('''
                INSERT INTO prediction_logs (user_id, input_data, prediction_result)
                VALUES (?, ?, ?)
            ''', (session['user_id'], json.dumps(input_data), str(prediction)))
            conn.commit()
            conn.close()
            
            flash(f'Prediction Result: {prediction}')
            return redirect(url_for('user_history'))
            
        except Exception as e:
            print(e)
            print("Error during prediction")
            print("error",e)
            flash(f'Error during prediction: {str(e)}')
        
    return render_template('predict.html')

# @app.route('/user/history')
# def user_history():
#     if 'role' not in session or session['role'] != 'user':
#         return redirect(url_for('login'))
        
#     conn = get_db_connection()
#     history = conn.execute('SELECT * FROM prediction_logs WHERE user_id = ? ORDER BY timestamp DESC', (session['user_id'],)).fetchall()
#     conn.close()
#     return render_template('history.html', history=history)


@app.route('/user/history')
def user_history():
    if 'role' not in session or session['role'] != 'user':
        return redirect(url_for('login'))
        
    conn = get_db_connection()
    history = conn.execute(
        'SELECT prediction_result FROM prediction_logs WHERE user_id = ? ORDER BY timestamp DESC',
        (session['user_id'],)
    ).fetchall()
    datahistory = conn.execute('SELECT * FROM prediction_logs WHERE user_id = ? ORDER BY timestamp DESC', (session['user_id'],)).fetchall()   
    conn.close()

    critical = high = medium = low = 0

    for row in history:
        result = row['prediction_result']
        level = result.split(",")[0].replace("(", "").replace("'", "").strip()

        if level == "Critical":
            critical += 1
        elif level == "High":
            high += 1
        elif level == "Medium":
            medium += 1
        elif level == "Low":
            low += 1

    return render_template(
        'history.html',
        history=datahistory,
        critical=critical,
        high=high,
        medium=medium,
        low=low
    )


if __name__ == '__main__':
    app.run(debug=True)
