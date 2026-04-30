from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import io
import base64
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

app = Flask(__name__)

# Cargar modelos
lr    = joblib.load('model_lr.pkl')
mlp   = joblib.load('model_mlp.pkl')
scaler = joblib.load('scaler.pkl')

FEATURES = ['age','sex','cp','trestbps','chol','fbs','restecg','thalach','exang','oldpeak','slope','ca','thal']

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    modelo = data.get('modelo', 'lr')
    valores = [float(data[f]) for f in FEATURES]
    arr = np.array(valores).reshape(1, -1)
    arr_scaled = scaler.transform(arr)

    model = lr if modelo == 'lr' else mlp
    pred = int(model.predict(arr_scaled)[0])
    prob = float(model.predict_proba(arr_scaled)[0][1])

    return jsonify({
        'prediccion': pred,
        'probabilidad': round(prob * 100, 2),
        'resultado': 'Con enfermedad cardíaca' if pred == 1 else 'Sin enfermedad cardíaca'
    })

@app.route('/predict_batch', methods=['POST'])
def predict_batch():
    modelo = request.form.get('modelo', 'lr')
    file = request.files['archivo']
    df = pd.read_csv(file)

    # Verificar que tenga columna target
    if 'target' not in df.columns:
        return jsonify({'error': 'El CSV debe tener una columna "target"'}), 400

    X = df[FEATURES].values
    y_true = df['target'].values
    X_scaled = scaler.transform(X)

    model = lr if modelo == 'lr' else mlp
    y_pred = model.predict(X_scaled)

    # Métricas
    acc  = round(accuracy_score(y_true, y_pred) * 100, 2)
    prec = round(precision_score(y_true, y_pred) * 100, 2)
    rec  = round(recall_score(y_true, y_pred) * 100, 2)
    f1   = round(f1_score(y_true, y_pred) * 100, 2)

    # Matriz de confusión como imagen base64
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4, 3))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Sin enf.', 'Con enf.'],
                yticklabels=['Sin enf.', 'Con enf.'])
    ax.set_ylabel('Real')
    ax.set_xlabel('Predicho')
    ax.set_title('Matriz de Confusión')
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=80, bbox_inches="tight")
    plt.close("all")
    buf.seek(0)
    img_b64 = base64.b64encode(buf.read()).decode('utf-8')

    return jsonify({
        'accuracy':  acc,
        'precision': prec,
        'recall':    rec,
        'f1':        f1,
        'total':     len(y_true),
        'matriz':    img_b64
    })

if __name__ == '__main__':
    app.run(debug=True)
