import http.server
import json
import os
import pickle
import socketserver
import urllib.parse
import pandas as pd

# Load the trained model
MODEL_FILE = "insurance_model.pkl"

if not os.path.exists(MODEL_FILE):
    raise FileNotFoundError(f"Model file '{MODEL_FILE}' not found! Run training first.")

with open(MODEL_FILE, "rb") as f:
    model = pickle.load(f)

PORT = 5000

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Medical Insurance Cost Predictor</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --primary: #2563eb;
            --primary-hover: #1d4ed8;
            --accent: #10b981;
            --danger: #ef4444;
            --bg: #0f172a;
            --card-bg: #1e293b;
            --card-border: #334155;
            --text-main: #f8fafc;
            --text-muted: #94a3b8;
            --input-bg: #0f172a;
            --input-border: #475569;
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: 'Inter', -apple-system, sans-serif;
        }

        body {
            background-color: var(--bg);
            color: var(--text-main);
            min-height: 100vh;
            display: flex;
            justify-content: center;
            align-items: center;
            padding: 24px 16px;
        }

        .container {
            max-width: 900px;
            width: 100%;
            background: var(--card-bg);
            border: 1px solid var(--card-border);
            border-radius: 20px;
            box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5);
            overflow: hidden;
            display: grid;
            grid-template-columns: 1fr 1fr;
        }

        @media (max-width: 768px) {
            .container {
                grid-template-columns: 1fr;
            }
        }

        .form-section {
            padding: 40px;
        }

        .header h1 {
            font-size: 1.6rem;
            font-weight: 700;
            background: linear-gradient(135deg, #60a5fa, #38bdf8);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 8px;
        }

        .header p {
            font-size: 0.875rem;
            color: var(--text-muted);
            margin-bottom: 28px;
        }

        .form-group {
            margin-bottom: 20px;
        }

        label {
            display: flex;
            justify-content: space-between;
            font-size: 0.875rem;
            font-weight: 500;
            color: var(--text-main);
            margin-bottom: 8px;
        }

        .badge {
            font-size: 0.75rem;
            padding: 2px 8px;
            border-radius: 9999px;
            background: #334155;
            color: #38bdf8;
            font-weight: 600;
        }

        input[type="number"], select {
            width: 100%;
            padding: 12px 16px;
            background: var(--input-bg);
            border: 1px solid var(--input-border);
            border-radius: 10px;
            color: var(--text-main);
            font-size: 0.95rem;
            outline: none;
            transition: border-color 0.2s;
        }

        input[type="number"]:focus, select:focus {
            border-color: var(--primary);
            box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.2);
        }

        .radio-group {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 12px;
        }

        .radio-card {
            position: relative;
        }

        .radio-card input {
            position: absolute;
            opacity: 0;
            cursor: pointer;
        }

        .radio-card label {
            display: flex;
            justify-content: center;
            align-items: center;
            padding: 12px;
            background: var(--input-bg);
            border: 1px solid var(--input-border);
            border-radius: 10px;
            cursor: pointer;
            font-size: 0.9rem;
            font-weight: 500;
            transition: all 0.2s;
            margin: 0;
        }

        .radio-card input:checked + label {
            border-color: var(--primary);
            background: rgba(37, 99, 235, 0.15);
            color: #60a5fa;
        }

        .radio-card.danger input:checked + label {
            border-color: var(--danger);
            background: rgba(239, 68, 68, 0.15);
            color: #f87171;
        }

        button.btn-predict {
            width: 100%;
            padding: 14px;
            background: linear-gradient(135deg, var(--primary), #3b82f6);
            color: white;
            border: none;
            border-radius: 12px;
            font-size: 1rem;
            font-weight: 600;
            cursor: pointer;
            transition: transform 0.1s, box-shadow 0.2s;
            margin-top: 10px;
        }

        button.btn-predict:hover {
            box-shadow: 0 10px 20px -5px rgba(37, 99, 235, 0.5);
        }

        button.btn-predict:active {
            transform: scale(0.98);
        }

        /* Result Panel */
        .result-section {
            background: linear-gradient(180deg, #1e293b 0%, #0f172a 100%);
            border-left: 1px solid var(--card-border);
            padding: 40px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }

        @media (max-width: 768px) {
            .result-section {
                border-left: none;
                border-top: 1px solid var(--card-border);
            }
        }

        .result-header h2 {
            font-size: 1.25rem;
            font-weight: 600;
            color: var(--text-muted);
            margin-bottom: 6px;
        }

        .price-card {
            background: rgba(15, 23, 42, 0.6);
            border: 1px solid var(--card-border);
            border-radius: 16px;
            padding: 24px;
            text-align: center;
            margin: 30px 0;
        }

        .price-label {
            font-size: 0.85rem;
            color: var(--text-muted);
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 8px;
        }

        .price-value {
            font-size: 2.75rem;
            font-weight: 800;
            color: #38bdf8;
            transition: all 0.3s ease;
        }

        .price-monthly {
            font-size: 0.95rem;
            color: var(--accent);
            font-weight: 500;
            margin-top: 6px;
        }

        .insights {
            font-size: 0.85rem;
            color: var(--text-muted);
            line-height: 1.6;
        }

        .insight-item {
            display: flex;
            align-items: center;
            gap: 10px;
            margin-bottom: 10px;
        }

        .insight-icon {
            font-size: 1.1rem;
        }

        .footer {
            font-size: 0.75rem;
            color: #64748b;
            text-align: center;
            margin-top: 20px;
        }
    </style>
</head>
<body>
    <div class="container">
        <!-- Input Form -->
        <div class="form-section">
            <div class="header">
                <h1>Insurance Estimator</h1>
                <p>Predict annual medical costs based on patient metrics</p>
            </div>

            <form id="calcForm">
                <div class="form-group">
                    <label>Age <span class="badge" id="ageBadge">30 years</span></label>
                    <input type="number" id="age" min="18" max="100" value="30" required>
                </div>

                <div class="form-group">
                    <label>Sex</label>
                    <div class="radio-group">
                        <div class="radio-card">
                            <input type="radio" name="sex" id="male" value="male">
                            <label for="male">Male</label>
                        </div>
                        <div class="radio-card">
                            <input type="radio" name="sex" id="female" value="female" checked>
                            <label for="female">Female</label>
                        </div>
                    </div>
                </div>

                <div class="form-group">
                    <label>Body Mass Index (BMI) <span class="badge" id="bmiBadge">Normal (24.5)</span></label>
                    <input type="number" step="0.1" id="bmi" min="10" max="60" value="24.5" required>
                </div>

                <div class="form-group">
                    <label>Number of Children</label>
                    <input type="number" id="children" min="0" max="10" value="1" required>
                </div>

                <div class="form-group">
                    <label>Smoker Status</label>
                    <div class="radio-group">
                        <div class="radio-card">
                            <input type="radio" name="smoker" id="smoker_no" value="no" checked>
                            <label for="smoker_no">Non-Smoker</label>
                        </div>
                        <div class="radio-card danger">
                            <input type="radio" name="smoker" id="smoker_yes" value="yes">
                            <label for="smoker_yes">Smoker</label>
                        </div>
                    </div>
                </div>

                <div class="form-group">
                    <label>US Region</label>
                    <select id="region">
                        <option value="northwest" selected>Northwest</option>
                        <option value="northeast">Northeast</option>
                        <option value="southeast">Southeast</option>
                        <option value="southwest">Southwest</option>
                    </select>
                </div>

                <button type="submit" class="btn-predict">Calculate Estimate</button>
            </form>
        </div>

        <!-- Result Card -->
        <div class="result-section">
            <div class="result-header">
                <h2>Estimated Charges</h2>
                <p>Trained with Random Forest Regressor</p>
            </div>

            <div class="price-card">
                <div class="price-label">Annual Insurance Cost</div>
                <div class="price-value" id="priceDisplay">$6,196.34</div>
                <div class="price-monthly" id="monthlyDisplay">~$516.36 / month</div>
            </div>

            <div class="insights">
                <div class="insight-item">
                    <span class="insight-icon">&#x1F4CA;</span>
                    <span id="smokerInsight">Non-smoker status saves an estimated $14,000+ per year.</span>
                </div>
                <div class="insight-item">
                    <span class="insight-icon">&#x2695;&#xFE0F;</span>
                    <span id="bmiInsight">BMI 24.5 is in the healthy weight range.</span>
                </div>
                <div class="insight-item">
                    <span class="insight-icon">&#x1F9D1;&#x200D;&#x1F91D;&#x200D;&#x1F9D1;</span>
                    <span>Holdout Test Accuracy: R&#178; = 0.8805</span>
                </div>
            </div>

            <div class="footer">
                Machine Learning Portfolio Project &bull; Built with Python & Scikit-Learn
            </div>
        </div>
    </div>

    <script>
        const bmiInput = document.getElementById('bmi');
        const bmiBadge = document.getElementById('bmiBadge');
        const ageInput = document.getElementById('age');
        const ageBadge = document.getElementById('ageBadge');

        function updateBmiBadge(val) {
            let cat = 'Normal';
            if (val < 18.5) cat = 'Underweight';
            else if (val >= 25 && val < 30) cat = 'Overweight';
            else if (val >= 30) cat = 'Obese';
            bmiBadge.innerText = `${cat} (${val})`;
        }

        bmiInput.addEventListener('input', (e) => updateBmiBadge(parseFloat(e.target.value) || 0));
        ageInput.addEventListener('input', (e) => ageBadge.innerText = `${e.target.value} years`);

        document.getElementById('calcForm').addEventListener('submit', async (e) => {
            e.preventDefault();

            const age = parseInt(document.getElementById('age').value);
            const sex = document.querySelector('input[name="sex"]:checked').value;
            const bmi = parseFloat(document.getElementById('bmi').value);
            const children = parseInt(document.getElementById('children').value);
            const smoker = document.querySelector('input[name="smoker"]:checked').value;
            const region = document.getElementById('region').value;

            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ age, sex, bmi, children, smoker, region })
                });

                const data = await response.json();
                if (data.status === 'success') {
                    const price = data.prediction;
                    document.getElementById('priceDisplay').innerText = '$' + price.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
                    document.getElementById('monthlyDisplay').innerText = `~$${(price / 12).toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })} / month`;

                    // Update insights
                    const smokerText = smoker === 'yes' 
                        ? 'Smoking significantly increases insurance premiums by 300%+.' 
                        : 'Non-smoker status saves an estimated $14,000+ per year.';
                    document.getElementById('smokerInsight').innerText = smokerText;

                    let bmiCat = 'healthy';
                    if (bmi >= 30) bmiCat = 'obese (higher rate)';
                    else if (bmi >= 25) bmiCat = 'overweight';
                    else if (bmi < 18.5) bmiCat = 'underweight';
                    document.getElementById('bmiInsight').innerText = `BMI ${bmi} is considered ${bmiCat}.`;
                }
            } catch (err) {
                console.error(err);
                alert('Prediction failed. Make sure the server is running.');
            }
        });
    </script>
</body>
</html>
"""

def predict_from_data(data):
    age = data.get("age", 30)
    sex = 1 if str(data.get("sex", "")).strip().lower() == "female" else 0
    bmi = float(data.get("bmi", 25.0))
    children = int(data.get("children", 0))
    smoker = 1 if str(data.get("smoker", "")).strip().lower() == "yes" else 0
    region = str(data.get("region", "")).strip().lower()

    row = {
        "age": age,
        "sex": sex,
        "bmi": bmi,
        "children": children,
        "smoker": smoker,
        "region_northwest": 1 if region == "northwest" else 0,
        "region_southeast": 1 if region == "southeast" else 0,
        "region_southwest": 1 if region == "southwest" else 0,
    }

    df = pd.DataFrame([row])
    prediction = model.predict(df)[0]
    return float(prediction)


class RequestHandler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path == "/predict":
            content_length = int(self.headers.get("Content-Length", 0))
            post_body = self.rfile.read(content_length)

            try:
                data = json.loads(post_body.decode("utf-8"))
                pred = predict_from_data(data)
                response = {
                    "status": "success",
                    "prediction": round(pred, 2)
                }
                status_code = 200
            except Exception as e:
                response = {
                    "status": "error",
                    "message": str(e)
                }
                status_code = 400

            self.send_response(status_code)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(response).encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        # Clean console output
        print(f"[{self.log_date_time_string()}] {args[0]} {args[1]}")


def run_server():
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("", PORT), RequestHandler) as httpd:
        print("=" * 60)
        print(f"Medical Insurance Prediction Server running at:")
        print(f"   http://localhost:{PORT}")
        print("=" * 60)
        print("Press Ctrl+C to stop the server.")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down server.")
            httpd.server_close()


if __name__ == "__main__":
    run_server()

