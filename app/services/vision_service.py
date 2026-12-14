def camera_screening_status() -> dict[str, str | bool | list[str]]:
    return {
        "enabled": True,
        "implemented_modules": ["camera capture"],
        "planned_modules": ["face analysis", "eye redness detection", "skin detection", "fatigue analysis"],
        "message": "Camera capture is wired in the UI; diagnostic CV modules are ready for OpenCV/MediaPipe integration.",
    }
