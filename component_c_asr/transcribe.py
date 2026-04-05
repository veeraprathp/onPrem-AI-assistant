import os
import numpy as np
import subprocess
import imageio_ffmpeg

# ---------------------------------------------------------------------------
# FFmpeg Bootstrapping (Windows‑safe)
# ---------------------------------------------------------------------------
# OpenAI Whisper internally calls `ffmpeg` via subprocess to decode audio.
# On many Windows machines ffmpeg is either missing or blocked by policy.
# We solve this by shipping ffmpeg inside `imageio_ffmpeg` and monkey‑patching
# Whisper's `load_audio` to call the correct binary path directly.
# This way the pipeline works out-of-the-box without system-level installs.
# ---------------------------------------------------------------------------

_FFMPEG_BIN = imageio_ffmpeg.get_ffmpeg_exe()

def _load_audio_patched(file: str, sr: int = 16000):
    """
    Drop-in replacement for whisper.audio.load_audio that uses
    the imageio_ffmpeg binary instead of expecting 'ffmpeg' on PATH.
    """
    cmd = [
        _FFMPEG_BIN,
        "-nostdin",
        "-threads", "0",
        "-i", file,
        "-f", "s16le",
        "-ac", "1",
        "-acodec", "pcm_s16le",
        "-ar", str(sr),
        "-",
    ]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(out, np.int16).flatten().astype(np.float32) / 32768.0

# Monkey-patch Whisper so it never tries to find 'ffmpeg' on its own
import whisper.audio
whisper.audio.load_audio = _load_audio_patched

import whisper

def transcribe_audio(file_path: str) -> str:
    """
    Transcribes a given local audio file using OpenAI's Whisper model.
    
    Why this approach?
    We use the 'base' model specifically because the task brief notes this program might run 
    on CPU-only laptops with 8GB RAM. The 'base' model is a great balance: it offers decently
    accurate German transcription without entirely exhausting system memory.
    
    In a real production environment, we'd scale this up to the 'large' model and employ
    Voice Activity Detection (VAD) via something like Silero to strip out silence beforehand,
    lowering compute costs.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Audio file not found at {file_path}")
        
    print(f"Loading Whisper 'base' model to transcribe {file_path}. This may take a moment...")
    
    try:
        # Load the model directly. `fp16=False` is critical if running on a standard CPU.
        model = whisper.load_model("base")
        
        # Transcribe. We don't force the language to 'de' here, but we could 
        # if we wanted slightly faster processing. We let Whisper auto-detect.
        result = model.transcribe(file_path, fp16=False)
        
        transcript = result.get("text", "").strip()
        print(f"Transcription successful. Found {len(transcript)} characters.")
        
        return transcript
        
    except Exception as e:
        print(f"Failed to transcribe audio: {e}")
        raise

if __name__ == "__main__":
    # Quick sanity check
    text = transcribe_audio("../data/test_query.mp3")
    print(f"Transcribed Text: {text}")
