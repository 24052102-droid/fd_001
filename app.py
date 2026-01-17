from flask import Flask, render_template, request
import subprocess, sys, os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

app = Flask(__name__)

FD_SCRIPT = {
    "FD001": "predict_fd001.py",
    "FD002": "predict_fd002.py",
    "FD003": "predict_fd003.py",
    "FD004": "predict_fd004.py"
}

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    fd = request.form["fd"]
    engine_id = request.form["engine_id"]

    script = FD_SCRIPT.get(fd)
    if not script:
        return render_template("result.html", error="Invalid dataset")

    process = subprocess.run(
        [sys.executable, script],
        input=f"{engine_id}\n",
        text=True,
        capture_output=True
    )

    output = process.stdout.strip()
    error = process.stderr.strip()

    if error and "tensorflow" not in error.lower():
        return render_template("result.html", error=error)

    if not output:
        return render_template("result.html", error="No output returned")

    return render_template(
        "result.html",
        fd=fd,
        engine_id=engine_id,
        output=output
    )

if __name__ == "__main__":
    app.run(debug=False, use_reloader=False)
