from shutil import which


def _command_status(
    key: str, command: str, display_name: str, install_guidance: str
) -> dict[str, str | None]:
    if which(command):
        return {
            "status": "ok",
            "command": command,
            "message": f"{display_name} is available on PATH.",
            "guidance": None,
        }

    return {
        "status": "missing",
        "command": command,
        "message": f"{display_name} is not available on PATH.",
        "guidance": install_guidance,
    }


def check_local_dependencies() -> dict[str, dict[str, str | None]]:
    return {
        "ffmpeg": _command_status(
            key="ffmpeg",
            command="ffmpeg",
            display_name="ffmpeg",
            install_guidance="Install FFmpeg and ensure the ffmpeg command is available to the backend process.",
        ),
        "ocr": _command_status(
            key="ocr",
            command="tesseract",
            display_name="OCR engine",
            install_guidance="Install Tesseract OCR and ensure the tesseract command is available to the backend process.",
        ),
    }
