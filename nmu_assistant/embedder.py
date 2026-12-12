"""Turns text into normalised vectors with a sentence-similarity model."""
import os
import re


class Embedder:
    def __init__(self, model_name):
        self.model_name = model_name
        self._model = None

    def load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # slow import

            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
            self._model = SentenceTransformer(_model_folder(self.model_name))

    def encode(self, texts):
        """Return one unit-length vector per text."""
        self.load()
        return self._model.encode(
            list(texts), normalize_embeddings=True, show_progress_bar=False
        )

    def encode_question(self, question):
        """Vector for a user's question. The dataset says "the university", not "NMU"."""
        return self.encode([re.sub(r"\b(the )?nmu\b", "the university", question, flags=re.I)])[0]


def _model_folder(model_name):
    """Folder of the model on this PC. Downloads it (about 500 MB) the first time."""
    from huggingface_hub import snapshot_download

    full_name = model_name if "/" in model_name else "sentence-transformers/" + model_name
    needed = ["*.json", "*.txt", "*.model", "*.safetensors", "1_Pooling/*"]
    skipped = ["onnx/*", "openvino/*"]
    try:
        folder = snapshot_download(full_name, local_files_only=True)
        if all(os.path.exists(os.path.join(folder, f)) for f in ("modules.json", "model.safetensors")):
            return folder
    except FileNotFoundError:
        pass
    return snapshot_download(full_name, allow_patterns=needed, ignore_patterns=skipped)
