def speech_to_text_ready() -> dict[str, str | bool]:
    return {
        "enabled": True,
        "browser_stt": True,
        "server_whisper_ready": False,
        "message": "Browser speech recognition is enabled. Whisper can be attached for server-side transcription.",
    }


def text_to_speech_script(text: str) -> str:
    return text
