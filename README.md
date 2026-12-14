<div align="center">
  <img src="static/logo.jpg" alt="Modrek Logo" width="110" />
  <h1>Modrek - Real-Time Egyptian Arabic Voice Fraud Defense</h1>
  <p><strong>AI-Powered Banking Vishing Detection During Live WebRTC Calls</strong></p>
  <p>
    <a href="https://9-205-92-204.sslip.io"><img src="https://img.shields.io/badge/Live%20Demo-Azure%20HTTPS-10b981?style=for-the-badge" alt="Live Demo"/></a>
    <img src="https://img.shields.io/badge/Accuracy-99.69%25-38bdf8?style=for-the-badge" alt="Accuracy"/>
    <img src="https://img.shields.io/badge/Latency-34.65ms%20CPU-f59e0b?style=for-the-badge" alt="Latency"/>
    <img src="https://img.shields.io/badge/NLP-MARBERTv2%20INT8-6366f1?style=for-the-badge" alt="MARBERTv2"/>
  </p>
</div>

## Overview
**Modrek** is a graduation project developed under **DEPI** to protect Egyptian banking customers against phone scams in real time. **Live App:** https://9-205-92-204.sslip.io

## Key Features
- **Caller-Only Isolation:** Two-way WebRTC + Metered TURN; only the caller's 16kHz PCM audio is analyzed.
- **Egyptian Arabic Streaming ASR:** Azure AI Speech (`ar-EG`) with 25 Egyptian banking phrase hints.
- **Hybrid Engine:** Fine-tuned `MARBERTv2` (ONNX INT8, 34.65 ms) + 2-turn context + 0ms Regex Guard.
- **Explainable Staged Alerts:** `SAFE -> WARNING -> SCAM_CONFIRMED` with audible alarm on receiver only.
- **Audio Forensic Scanner:** Upload `.mp3/.wav/.m4a` files for a full risk timeline (`/api/analyze-audio`).

## System Architecture
- **Audio Capture:** WebRTC + Metered TURN; caller 16kHz PCM streamed via WebSocket (`/ws/ai`).
- **ASR:** Azure AI Speech (`ar-EG`) with a 25-phrase Egyptian banking `PhraseListGrammar`.
- **Classifier:** `UBC-NLP/MARBERTv2` (ONNX INT8, **34.65 ms** CPU) + `deque(maxlen=2)` + 0ms Regex Guard.
- **Alerting:** `SAFE -> WARNING -> SCAM_CONFIRMED` with Explainable AI reasons on receiver screen only.

## Benchmarks (Zero-Leakage Evaluation)
| Metric | Value | Details |
| :--- | :--- | :--- |
| **Dataset** | 394 Calls / 1,614 Turns | 231 Scam (58.6%) & 163 Safe (41.4%), TF-IDF Cluster GroupSplit |
| **Test Accuracy** | **99.69%** | 318 unseen test turns (balanced training: 2,218 rows) |
| **Scam F1-Score** | **99.50%** | **100.0% Recall** / 99.0% Precision |
| **CPU Latency** | **34.65 ms** | ~9.8x speedup vs PyTorch FP32 (338.80 ms) via `MatMul + QUInt8` |

## Setup
1. Download `final_scam_model.zip` from **[Releases](https://github.com/Omar-A-Mostafa/depi-graduation-project/releases)** (weights are >100 MB) and extract into `deploy_package/`.
2. Install & run: `pip install -r requirements.txt && cp .env.example .env && uvicorn app:app --host 0.0.0.0 --port 8000`

## Project Team
- **Omar Ashraf Mostafa** — *Team Leader*
- **Abd Al-Rahman Ahmed Moftah** — *Team Member*
- **Asmaa Ahmed Amin** — *Team Member*
- **Basmala Waleed Mahmoud** — *Team Member*
- **Salah Khaled Salah** — *Team Member*
