"""Film -> rozpoznanie mowy -> mowcy -> tlumaczenie -> glosy -> gotowy film."""
import gc
import json
import os
import subprocess
import sys
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import models

ASR_SR = 16000
OUT_SR = 22050
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# kod -> (nazwa, kod NLLB)
LANGS = {
    "pl": ("Polski", "pol_Latn"), "en": ("Angielski", "eng_Latn"),
    "de": ("Niemiecki", "deu_Latn"), "es": ("Hiszpański", "spa_Latn"),
    "fr": ("Francuski", "fra_Latn"), "it": ("Włoski", "ita_Latn"),
    "pt": ("Portugalski", "por_Latn"), "ru": ("Rosyjski", "rus_Cyrl"),
    "uk": ("Ukraiński", "ukr_Cyrl"), "cs": ("Czeski", "ces_Latn"),
    "sk": ("Słowacki", "slk_Latn"), "nl": ("Niderlandzki", "nld_Latn"),
    "sv": ("Szwedzki", "swe_Latn"), "ro": ("Rumuński", "ron_Latn"),
    "hu": ("Węgierski", "hun_Latn"), "tr": ("Turecki", "tur_Latn"),
    # ponizsze tylko jako jezyk zrodlowy (brak glosu)
    "ja": ("Japoński", "jpn_Jpan"), "ko": ("Koreański", "kor_Hang"),
    "zh": ("Chiński", "zho_Hans"), "ar": ("Arabski", "arb_Arab"),
    "hi": ("Hindi", "hin_Deva"),
}
SOURCE_ONLY = {"ja", "ko", "zh", "ar", "hi"}


class Cancelled(Exception):
    pass


@dataclass
class Utterance:
    start: float
    end: float
    speaker: int
    text: str
    translated: str = ""


# ---------------------------------------------------------------- audio
def ffmpeg_exe():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def run_ffmpeg(args):
    result = subprocess.run([ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", *args],
                            capture_output=True, creationflags=NO_WINDOW)
    if result.returncode != 0:
        raise RuntimeError("FFmpeg: " + result.stderr.decode("utf-8", "replace")[-800:])
    return result.stdout


def load_audio(path, sr):
    # aresample=async/first_pts=0 zachowuje synchronizacje, gdy dzwiek startuje pozniej niz obraz
    raw = run_ffmpeg(["-i", str(path), "-vn", "-af", "aresample=async=1:first_pts=0",
                      "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1"])
    audio = np.frombuffer(raw, dtype=np.float32).copy()
    if not audio.size:
        raise RuntimeError("W tym pliku nie ma dźwięku.")
    return audio


def resample(audio, factor):
    """factor > 1: krocej (i wyzej), factor < 1: dluzej (i nizej)."""
    if abs(factor - 1) < 1e-6 or not audio.size:
        return audio
    count = max(1, int(round(len(audio) / factor)))
    return np.interp(np.arange(count) * factor, np.arange(len(audio)), audio).astype(np.float32)


def median_pitch(audio, sr, max_frames=400):
    """Przyblizona wysokosc glosu w Hz (0, gdy nie da sie okreslic)."""
    size = int(0.04 * sr)
    low, high = int(sr / 400), int(sr / 60)
    starts = range(0, max(0, len(audio) - size), size)
    step = max(1, len(starts) // max_frames)
    values = []
    for s in starts[::step]:
        frame = audio[s:s + size] - np.mean(audio[s:s + size])
        if np.sqrt(np.mean(frame ** 2)) < 0.01:
            continue
        spec = np.fft.rfft(frame, 2 * size)
        corr = np.fft.irfft(np.abs(spec) ** 2)[:high + 1]
        if corr[0] <= 0:
            continue
        corr = corr / corr[0]
        part = corr[low:high]
        best = part.max()
        if best < 0.4:
            continue
        # pierwszy mocny szczyt (unika bledu o oktawe)
        i = int(np.argmax(part >= 0.85 * best))
        while i + 1 < len(part) and part[i + 1] > part[i]:
            i += 1
        values.append(sr / (low + i))
    return float(np.median(values)) if values else 0.0


# ---------------------------------------------------------------- mowa i mowcy
def transcribe(audio, source, size, log, progress, check):
    from faster_whisper import WhisperModel
    model = WhisperModel(str(models.whisper_dir(size, log)), device="cpu", compute_type="int8",
                         cpu_threads=max(1, (os.cpu_count() or 4) - 1))
    segments, info = model.transcribe(audio, language=source, word_timestamps=True,
                                      vad_filter=True, beam_size=3,
                                      condition_on_previous_text=False)
    words = []
    duration = len(audio) / ASR_SR
    for seg in segments:
        check()
        words += [(w.start, w.end, w.word) for w in (seg.words or [])]
        progress(min(1.0, seg.end / duration))
    language = info.language
    del model
    gc.collect()
    return words, language


def diarize_worker(npy, out, speakers, seg, emb):
    """Uruchamiane w osobnym procesie (osobne biblioteki ONNX, zwolniona pamiec)."""
    import sherpa_onnx
    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=seg)),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=emb),
        clustering=sherpa_onnx.FastClusteringConfig(num_clusters=speakers or -1, threshold=0.7),
        min_duration_on=0.3, min_duration_off=0.5)
    result = sherpa_onnx.OfflineSpeakerDiarization(config).process(np.load(npy)).sort_by_start_time()
    Path(out).write_text(json.dumps([(r.start, r.end, r.speaker) for r in result]))


def diarize(audio, speakers, log):
    if speakers == 1:
        return []
    seg, emb = models.diarization_files(log)
    with tempfile.TemporaryDirectory() as tmp:
        npy, out = os.path.join(tmp, "a.npy"), os.path.join(tmp, "t.json")
        np.save(npy, audio)
        result = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--diarize", npy, out,
             str(speakers), str(seg), str(emb)],
            capture_output=True, creationflags=NO_WINDOW)
        if result.returncode != 0:
            log("UWAGA: nie udało się rozpoznać mówców, użyję jednego głosu.")
            log(result.stderr.decode("utf-8", "replace")[-600:])
            return []
        return json.loads(Path(out).read_text())


def speaker_at(start, end, turns):
    if not turns:
        return 0
    def score(turn):
        overlap = min(end, turn[1]) - max(start, turn[0])
        return overlap  # ujemne = odleglosc od fragmentu
    return max(turns, key=score)[2]


def build_utterances(words, turns, max_len=12.0, max_gap=0.8):
    """Laczy slowa w zdania; nowe zdanie przy zmianie mowcy, kropce lub pauzie."""
    result = []
    closed = True
    for start, end, word in words:
        speaker = speaker_at(start, end, turns)
        last = result[-1] if result else None
        if (closed or speaker != last.speaker or start - last.end > max_gap
                or end - last.start > max_len):
            result.append(Utterance(start, end, speaker, word))
        else:
            last.end = end
            last.text += word
        closed = word.strip().endswith((".", "?", "!", "。", "？", "！", "…"))
    for u in result:
        u.text = u.text.strip()
    return [u for u in result if any(c.isalnum() for c in u.text)]


# ---------------------------------------------------------------- tlumaczenie
def translate(utterances, source, target, log, progress, check):
    if source == target:
        for u in utterances:
            u.translated = u.text
        return
    import ctranslate2
    import sentencepiece
    folder = models.nllb_dir(log)
    tokenizer = sentencepiece.SentencePieceProcessor(
        model_file=str(folder / "sentencepiece.bpe.model"))
    translator = ctranslate2.Translator(str(folder), device="cpu", compute_type="int8",
                                        intra_threads=max(1, (os.cpu_count() or 4) - 1))
    src, tgt = LANGS[source][1], LANGS[target][1]
    for i in range(0, len(utterances), 8):
        check()
        batch = utterances[i:i + 8]
        tokens = [[src] + tokenizer.encode(u.text, out_type=str) + ["</s>"] for u in batch]
        results = translator.translate_batch(
            tokens, target_prefix=[[tgt]] * len(batch), beam_size=2,
            max_decoding_length=256, repetition_penalty=1.1, no_repeat_ngram_size=4)
        for u, r in zip(batch, results):
            u.translated = tokenizer.decode(r.hypotheses[0][1:]).strip()
        progress(min(1.0, (i + len(batch)) / len(utterances)))
    del translator
    gc.collect()


# ---------------------------------------------------------------- glosy
class Speech:
    """Synteza mowy Piper z pamiecia zaladowanych glosow."""

    def __init__(self):
        self.loaded = {}

    def say(self, text, voice, speed=1.0):
        from piper import PiperVoice, SynthesisConfig
        path, speaker_id, shift = voice
        if path not in self.loaded:
            config = json.loads(Path(str(path) + ".json").read_text(encoding="utf-8"))
            base = config.get("inference", {}).get("length_scale", 1.0)
            self.loaded[path] = (PiperVoice.load(str(path)), base)
        model, base = self.loaded[path]
        settings = SynthesisConfig(speaker_id=speaker_id, length_scale=base * shift / speed)
        parts, rate = [], OUT_SR
        for chunk in model.synthesize(text, syn_config=settings):
            parts.append(np.frombuffer(chunk.audio_int16_bytes, dtype=np.int16))
            rate = chunk.sample_rate
        if not parts:
            return np.zeros(0, np.float32)
        audio = np.concatenate(parts).astype(np.float32) / 32768
        audio = resample(audio, shift * rate / OUT_SR)
        loud = np.flatnonzero(np.abs(audio) > 0.01)  # obciecie ciszy
        return audio[loud[0]:loud[-1] + 1] if loud.size else audio[:0]


def voice_pool(speech, target, wanted, log):
    """Lista (sciezka, id_mowcy, wysokosc_Hz) dostepnych glosow."""
    available = models.voice_list(target, log)
    if not available:
        raise RuntimeError("Brak głosu dla wybranego języka.")
    sample = {"pl": "Dzień dobry, to jest próbka mojego głosu.",
              "ru": "Добрый день, это пример моего голоса.",
              "uk": "Добрий день, це приклад мого голосу."}.get(target, "Hello, this is my voice.")
    pool = []
    limit = max(5, wanted + 2)
    for voice in available[:limit]:
        path = models.voice_path(voice, log)
        count = voice.get("num_speakers", 1)
        ids = [None] if count <= 1 else list(range(0, count, max(1, count // 4)))[:4]
        for speaker_id in ids:
            try:
                audio = speech.say(sample, (path, speaker_id, 1.0))
                pool.append((path, speaker_id, median_pitch(audio, OUT_SR) or 150.0))
            except Exception as error:  # uszkodzony lub niezgodny glos
                log(f"Pomijam głos {voice['key']}: {error}")
                break
    if not pool:
        raise RuntimeError("Żaden głos nie działa. Sprawdź instalację piper-tts.")
    return pool


def assign_voices(pitches, pool, split=165.0):
    """pitches: {mowca: Hz} w kolejnosci waznosci -> {mowca: (sciezka, id, przesuniecie)}."""
    chosen, used = {}, set()
    for speaker, pitch in pitches.items():
        pitch = pitch or 130.0
        female = pitch >= split
        options = []
        for index, (path, speaker_id, voice_hz) in enumerate(pool):
            for shift in (1.0, 0.88, 1.12, 0.80, 1.22):
                if (index, shift) in used:
                    continue
                result_hz = voice_hz * shift
                cost = (((result_hz >= split) != female) * 10
                        + abs(shift - 1) * 4
                        + abs(np.log2(result_hz / pitch))
                        + sum(1.5 for used_index, _ in used if used_index == index))
                options.append((cost, index, shift))
        if not options:  # bardzo duzo mowcow - zaczynamy od nowa
            used.clear()
            options = [(0, 0, 1.0)]
        _, index, shift = min(options)
        used.add((index, shift))
        chosen[speaker] = (pool[index][0], pool[index][1], shift)
    return chosen


def dub(utterances, voices, speech, duration, progress, check):
    """Zwraca [(start_s, audio)] - kwestie nie nachodza na siebie."""
    clips, cursor = [], 0.0
    for i, u in enumerate(utterances):
        check()
        if u.translated:
            start = max(u.start, cursor)
            next_start = utterances[i + 1].start if i + 1 < len(utterances) else duration
            slot = max(next_start - start, 0.5)
            audio = speech.say(u.translated, voices[u.speaker])
            if len(audio) / OUT_SR > slot * 1.05:
                speed = min(len(audio) / OUT_SR / slot, 1.6)
                audio = speech.say(u.translated, voices[u.speaker], speed)
            clips.append((start, audio))
            cursor = start + len(audio) / OUT_SR + 0.05
        progress((i + 1) / len(utterances))
    return clips


def mix(original, clips, utterances, volume):
    """Scisza oryginal tylko tam, gdzie ktos mowi (muzyka w przerwach zostaje)."""
    end = max([len(original)] + [int(s * OUT_SR) + len(a) for s, a in clips])
    out = np.zeros(end, np.float32)
    out[:len(original)] = original
    gain = np.ones(end, np.float32)
    spans = [(u.start, u.end) for u in utterances]
    spans += [(s, s + len(a) / OUT_SR) for s, a in clips]
    fade = int(0.1 * OUT_SR)
    for a, b in spans:
        i, j = max(0, int(a * OUT_SR)), min(end, int(b * OUT_SR))
        if j <= i:
            continue
        gain[i:j] = np.minimum(gain[i:j], volume)
        left = max(0, i - fade)
        gain[left:i] = np.minimum(gain[left:i], np.linspace(1, volume, i - left))
        right = min(end, j + fade)
        gain[j:right] = np.minimum(gain[j:right], np.linspace(volume, 1, right - j))
    out *= gain
    for start, audio in clips:
        i = int(start * OUT_SR)
        out[i:i + len(audio)] += audio
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 0.98:
        out *= 0.98 / peak
    return out


# ---------------------------------------------------------------- zapis
def write_wav(path, audio):
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(OUT_SR)
        f.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())


def timestamp(seconds):
    ms = int(round(seconds * 1000))
    return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"


def write_srt(path, utterances):
    blocks = [f"{n}\n{timestamp(u.start)} --> {timestamp(u.end)}\n{u.translated}\n"
              for n, u in enumerate(utterances, 1)]
    Path(path).write_text("\n".join(blocks), encoding="utf-8-sig")


def mux(video, audio_wav, out):
    base = ["-i", str(video), "-i", str(audio_wav), "-map", "0:v:0?", "-map", "1:a:0",
            "-c:a", "aac", "-b:a", "160k"]
    try:
        run_ffmpeg(base + ["-c:v", "copy", str(out)])
    except RuntimeError:  # kodek nie pasuje do MP4 - przekodowanie obrazu
        run_ffmpeg(base + ["-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
                           "-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                           str(out)])


def free_name(video, target):
    video = Path(video)
    out = video.with_name(f"{video.stem}_{target}.mp4")
    n = 2
    while out.exists():
        out = video.with_name(f"{video.stem}_{target}_{n}.mp4")
        n += 1
    return out


# ---------------------------------------------------------------- calosc
def process(video, source, target, size, speakers, volume, log, progress, cancel):
    def check():
        if cancel.is_set():
            raise Cancelled()

    def stage(a, b):
        return lambda x: progress(a + (b - a) * x)

    log("1/6 Wyciągam dźwięk z filmu...")
    audio16 = load_audio(video, ASR_SR)
    original = load_audio(video, OUT_SR)
    duration = len(original) / OUT_SR
    progress(0.03)

    log("2/6 Rozpoznaję mowę (to trwa najdłużej)...")
    words, detected = transcribe(audio16, source, size, log, stage(0.03, 0.45), check)
    source = source or detected
    if source not in LANGS:
        raise RuntimeError(f"Wykryty język '{source}' nie jest obsługiwany.")
    if not words:
        raise RuntimeError("Nie znalazłem mowy w tym filmie.")
    check()

    log("3/6 Rozpoznaję, kto mówi...")
    turns = diarize(audio16, speakers, log)
    utterances = build_utterances(words, turns)
    del audio16
    progress(0.55)

    log(f"4/6 Tłumaczę: {LANGS[source][0]} -> {LANGS[target][0]}...")
    translate(utterances, source, target, log, stage(0.55, 0.70), check)

    log("5/6 Dobieram głosy i nagrywam dubbing...")
    totals, samples = {}, {}
    for u in utterances:
        totals[u.speaker] = totals.get(u.speaker, 0) + u.end - u.start
        samples.setdefault(u.speaker, []).append(
            original[int(u.start * OUT_SR):int(u.end * OUT_SR)])
    order = sorted(totals, key=totals.get, reverse=True)
    pitches = {s: median_pitch(np.concatenate(samples[s]), OUT_SR) for s in order}
    speech = Speech()
    voices = assign_voices(pitches, voice_pool(speech, target, len(order), log))
    for n, s in enumerate(order, 1):
        log(f"   Osoba {n}: {Path(voices[s][0]).stem} (ton x{voices[s][2]:.2f})")
    clips = dub(utterances, voices, speech, duration, stage(0.72, 0.92), check)

    log("6/6 Składam film...")
    out = free_name(video, target)
    with tempfile.TemporaryDirectory() as tmp:
        wav = os.path.join(tmp, "dub.wav")
        write_wav(wav, mix(original, clips, utterances, volume))
        check()
        mux(video, wav, out)
    write_srt(out.with_suffix(".srt"), utterances)
    progress(1.0)
    return out


if __name__ == "__main__" and len(sys.argv) == 7 and sys.argv[1] == "--diarize":
    diarize_worker(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5], sys.argv[6])
