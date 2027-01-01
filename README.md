# AI Singing Studio (v0.1, untested)

## Get the installer
1. Create a GitHub repository and upload everything here, including the `.github` folder.
2. Open Actions > Build Windows installer > Run workflow.
3. Download the `installer` artifact and run `Setup_AI_Singing_Studio.exe`.

Local build instead: install Python 3.11 and Inno Setup 6, then run the commands in `.github/workflows/build.yml`.

## Get the model (once)
Clone the official Wav2Lip repository, download a checkpoint from the links in its README,
copy `export_onnx.py` into the clone, `pip install torch onnx`, and run it. Select the `.onnx` file in the app.
This step needs Python; end users only need the finished `.onnx` file.

## Use
Choose a photo or video, an audio file and the model, tick consent, then Generate.
Errors are logged to `ai_singing_studio.log` in your user folder.

## Licences
- Wav2Lip code and weights: research / personal, NON-COMMERCIAL only. Replace before selling.
- PySide6: LGPL. The bundled FFmpeg includes GPL parts (x264). OpenCV: Apache-2.0. librosa: ISC.
- ONNX Runtime: MIT. Check all terms before distributing.

## Not in v0.1
Head movement and blinking, vocal separation, lyrics editing, demo gallery, model downloader,
identity scoring, previews, saved projects, icon, tests and test report.

## Limits
A photo gets mouth movement only. Music is not separated from vocals, which can weaken sync.
The mouth is generated at 96x96, so it looks soft at 1080p. Face detection works best head-on.
A video shorter than the audio loops. The video's original sound is replaced.
