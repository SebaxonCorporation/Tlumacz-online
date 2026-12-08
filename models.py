"""Pobieranie i przechowywanie lokalnych modeli (folder ./models)."""
import json
from pathlib import Path

MODELS = Path(__file__).resolve().parent / "models"

NLLB_REPO = "skywood/nllb-200-distilled-600M-ct2-int8"
NLLB_FILES = ["config.json", "model.bin", "sentencepiece.bpe.model", "shared_vocabulary.json"]
SEG_REPO = "csukuangfj/sherpa-onnx-pyannote-segmentation-3-0"
EMB_REPO = "csukuangfj/speaker-embedding-models"
EMB_FILE = "nemo_en_titanet_small.onnx"
VOICES_REPO = "rhasspy/piper-voices"


def _get(repo, filename, folder, log):
    """Pobiera plik tylko, gdy go jeszcze nie ma (potem dziala bez internetu)."""
    path = folder / filename
    if not path.exists():
        from huggingface_hub import hf_hub_download
        log(f"Pobieram: {repo}/{filename}")
        hf_hub_download(repo_id=repo, filename=filename, local_dir=str(folder))
    return path


def whisper_dir(size, log):
    folder = MODELS / f"whisper-{size}"
    if not (folder / ".gotowe").exists():
        from faster_whisper import download_model
        log(f"Pobieram model rozpoznawania mowy Whisper '{size}'...")
        download_model(size, output_dir=str(folder))
        (folder / ".gotowe").touch()
    return folder


def nllb_dir(log):
    folder = MODELS / "nllb"
    for name in NLLB_FILES:
        _get(NLLB_REPO, name, folder, log)
    return folder


def diarization_files(log):
    seg = _get(SEG_REPO, "model.onnx", MODELS / "segmentation", log)
    emb = _get(EMB_REPO, EMB_FILE, MODELS / "embedding", log)
    return seg, emb


def voice_list(lang, log):
    """Glosy Piper dla jezyka, od najlepszych dla slabego PC."""
    path = _get(VOICES_REPO, "voices.json", MODELS / "piper", log)
    data = json.loads(path.read_text(encoding="utf-8"))
    rank = {"medium": 0, "high": 1, "low": 2, "x_low": 3}
    found = [v for v in data.values() if v["language"]["family"] == lang]
    found.sort(key=lambda v: (v["language"]["code"] not in ("en_US", "es_ES", "pt_BR", f"{lang}_{lang.upper()}"),
                              rank.get(v["quality"], 9), v["key"]))
    return found


def voice_path(voice, log):
    onnx = None
    for name in voice["files"]:
        if name.endswith((".onnx", ".onnx.json")):
            path = _get(VOICES_REPO, name, MODELS / "piper", log)
            if name.endswith(".onnx"):
                onnx = path
    return onnx


def download_all(whisper_size, target_lang, log):
    whisper_dir(whisper_size, log)
    nllb_dir(log)
    diarization_files(log)
    for voice in voice_list(target_lang, log)[:5]:
        voice_path(voice, log)
    log("Modele gotowe. Mozna pracowac bez internetu.")
