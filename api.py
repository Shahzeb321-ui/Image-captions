from base64 import b64decode
from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen
import pickle

import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_model.keras"
TOKENIZER_PATH = BASE_DIR / "tokenizer.pkl"
IMAGE_SIZE = (299, 299)
FEATURE_DIM = 2048

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST", "OPTIONS"],
    allow_headers=["*"],
)


class PredictionRequest(BaseModel):
    request_id: str
    filename: str = "Uploaded image"
    data_url: str | None = None
    image_url: str | None = None
    max_seq_length: int = 20
    beam_width: int = 5


def load_assets():
    import tensorflow as tf

    model = tf.keras.models.load_model(MODEL_PATH)
    with TOKENIZER_PATH.open("rb") as tokenizer_file:
        tokenizer = pickle.load(tokenizer_file)
    encoder = tf.keras.applications.InceptionV3(
        weights="imagenet",
        include_top=False,
        pooling="avg",
    )
    decode = tf.function(
        lambda inputs: model(inputs, training=False),
        reduce_retracing=True,
    )
    return model, tokenizer, encoder, decode


MODEL_ASSETS = None


def fetch_image(request):
    if request.data_url:
        _, encoded = request.data_url.split(",", 1)
        data = b64decode(encoded)
    else:
        http_request = Request(
            request.image_url,
            headers={"User-Agent": "CaptionNet/1.0"},
        )
        with urlopen(http_request, timeout=30) as response:
            data = response.read()
    return Image.open(BytesIO(data)).convert("RGB")


@app.post("/predict")
def predict(request: PredictionRequest):
    global MODEL_ASSETS
    if MODEL_ASSETS is None:
        MODEL_ASSETS = load_assets()

    import tensorflow as tf

    model, tokenizer, encoder, decode = MODEL_ASSETS
    image = fetch_image(request)
    resized = image.resize(IMAGE_SIZE)
    array = tf.keras.utils.img_to_array(resized)
    array = np.expand_dims(array, axis=0)
    array = tf.keras.applications.inception_v3.preprocess_input(array)
    features = encoder.predict(array, verbose=0).reshape(1, FEATURE_DIM)

    input_shapes = model.input_shape
    feature_index = next(
        index for index, shape in enumerate(input_shapes)
        if len(shape) == 2 and shape[-1] == FEATURE_DIM
    )
    sequence_index = next(
        index for index, shape in enumerate(input_shapes)
        if len(shape) == 2 and index != feature_index
    )
    model_max_length = int(input_shapes[sequence_index][1])
    sequence_limit = min(model_max_length, request.max_seq_length)
    beam_width = max(1, min(7, request.beam_width))

    beams = [([tokenizer.word_index["startseq"]], 0.0)]
    completed = []
    for _ in range(sequence_limit):
        sequences = [sequence for sequence, _ in beams]
        padded = tf.keras.utils.pad_sequences(
            sequences,
            maxlen=model_max_length,
            padding="pre",
        )
        inputs = [None, None]
        inputs[feature_index] = np.repeat(features, len(beams), axis=0)
        inputs[sequence_index] = padded
        predictions = decode(inputs).numpy()

        candidates = []
        for (sequence, score), prediction in zip(beams, predictions):
            log_probabilities = np.log(np.clip(prediction, 1e-12, 1.0))
            next_indices = np.argsort(log_probabilities)[-beam_width:]

            for next_index in next_indices:
                next_sequence = sequence + [int(next_index)]
                next_score = float(score + log_probabilities[next_index])
                word = tokenizer.index_word.get(int(next_index))
                if word == "endseq":
                    completed.append((next_sequence, next_score))
                else:
                    candidates.append((next_sequence, next_score))

        beams = sorted(candidates, key=lambda item: item[1], reverse=True)[:beam_width]
        if not beams:
            break

    results = []
    for sequence, score in sorted(completed + beams, key=lambda item: item[1], reverse=True)[:beam_width]:
        words = [
            tokenizer.index_word.get(index)
            for index in sequence[1:]
            if tokenizer.index_word.get(index) not in (None, "endseq")
        ]
        if words:
            results.append({
                "caption": " ".join(words),
                "log_prob": round(score, 3),
            })

    return {
        "request_id": request.request_id,
        "filename": request.filename,
        "predictions": results,
    }
