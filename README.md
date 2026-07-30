# UrbanSound8K Sound Classification — MLOps Pipeline

## Project Description
An end-to-end machine learning pipeline that classifies 10 categories of urban sounds
(air conditioner, car horn, children playing, dog bark, drilling, engine idling, gun shot,
jackhammer, siren, street music) using the UrbanSound8K dataset. Audio clips are converted
to mel-spectrograms and classified using a MobileNetV2 transfer-learning model (ImageNet
pretrained base, frozen, with a custom classification head).

The system covers the full ML lifecycle: data acquisition, preprocessing, model training
and evaluation, a FastAPI backend for prediction and retraining, a web dashboard with data
visualizations, and deployment.

## Live Demo
- **Video Demo:** [ADD YOUR YOUTUBE LINK HERE]
- **Live URL:** [ADD YOUR NGROK OR DEPLOYED URL HERE] (note: this uses an ngrok tunnel;
  it is live only while the local server is running — see Setup below to run it yourself)

## Results Summary
- **Test accuracy:** 70.61%
- **Test F1 (weighted):**  0.7009
- **Test Precision (weighted):** 0.7228
- **Test Recall (weighted):** 0.7061
- Full breakdown, confusion matrix, and per-class metrics are in `notebook/urban_sound8k.ipynb`

## Project Structure

urbansound_mlops/
├── README.md
├── main.py                  # FastAPI app: /predict, /upload, /retrain, /uptime
├── Dockerfile
├── requirements.txt
├── notebook/
│   └── urban_sound8k.ipynb  # data prep, training, evaluation
├── src/
│   ├── preprocessing.py     # audio -> mel-spectrogram -> model-ready array
│   ├── prediction.py        # model loading + single-file prediction
│   └── model.py
├── static/
│   └── index.html           # dashboard: predict, upload, retrain, visualizations
├── data/
│   ├── train/
│   └── test/                # sample .wav files for demo/testing
└── models/
    └── urbansound_mobilenetv2.weights.h5


## Setup Instructions

### 1. Clone and install dependencies

git clone https://github.com/shomere/urbansound-mlops
cd urbansound_mlops
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt


### 2. Run the API + dashboard

uvicorn main:app --reload

Then open `http://127.0.0.1:8000/static/index.html` in your browser.

### 3. (Optional) Run with Docker

docker build -t urbansound-api .
docker run -p 8000:8000 urbansound-api


### 4. Using the dashboard
- **Predict:** choose a `.wav` file (samples in `data/test/`) and click Predict
- **Upload + Retrain:** select one or more `.wav` files (filenames must follow the
  UrbanSound8K convention `ID-classID-occurrence-slice.wav` so the class label can be
  read from the filename), click Upload, then Retrain, then Check Status

## Retraining Design Notes
Retraining loads the existing trained model's weights as a pretrained base (not from
scratch), fine-tunes on newly uploaded data in a background task, saves the updated
weights, and reloads them into the live serving model — so predictions reflect the
retrained model immediately without a server restart.

## Flood/Load Testing
[ADD YOUR LOCUST RESULTS HERE IF COMPLETED, OR NOTE IF SKIPPED DUE TO TIME CONSTRAINTS]

## Known Limitations
- Retraining demo uses very small sample batches (2-4 files) to demonstrate the mechanism
  quickly; this can cause visible overfitting (e.g. 100% confidence) which is expected
  behavior given the tiny batch size, not a bug in the pipeline.
- Live demo URL uses ngrok and requires the local server to remain running.
