import os
import re
import time
import uuid
import asyncio
import threading
import subprocess
from collections import deque
from dotenv import load_dotenv
import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer
import azure.cognitiveservices.speech as speechsdk
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

load_dotenv()
SPEECH_KEY = os.getenv("AZURE_SPEECH_KEY", "")
SPEECH_REGION = os.getenv("AZURE_SPEECH_REGION", "italynorth")

assert SPEECH_KEY, "AZURE_SPEECH_KEY is missing in .env"

print("Loading MARBERTv2 ONNX INT8 on Azure CPU...")
nlp_tokenizer = AutoTokenizer.from_pretrained("deploy_package/tokenizer")
sess_opts = ort.SessionOptions()
sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
sess_opts.intra_op_num_threads = 2
nlp_session = ort.InferenceSession(
    "deploy_package/marbert_scam_int8.onnx",
    sess_options=sess_opts,
    providers=["CPUExecutionProvider"],
)

_dummy = nlp_tokenizer("الو مساء الخير", "مليني رقم الفيزا", return_tensors="np", truncation=True, max_length=96)
_ = nlp_session.run(None, {k: _dummy[k].astype(np.int64) for k in ["input_ids", "attention_mask", "token_type_ids"]})
print("MARBERTv2 ONNX INT8 Ready!")

BANKING_PHRASES = [
    "البنك المركزي المصري", "البنك الأهلي المصري", "بنك مصر", "بنك القاهرة",
    "خدمة العملاء", "تحديث بيانات", "تحصين بيانات", "إيقاف الحساب",
    "فيزا كارت", "كارت ميزة", "16 رقم", "تاريخ الانتهاء",
    "الرقم السري", "كود التأكيد", "كود التفعيل", "OTP", "CVV",
    "فودافون كاش", "إنستاباي", "نجمة 9", "أني ديسك", "شريحة صفراء",
    "يبدأوا بخمسة ولا بأربعة", "وش وضهر الكارت", "صور الكارت"
]

def normalize_ar(text: str) -> str:
    t = str(text)
    replacements = [
        (r'أوتوبي|اوتوبي|أوتيبي|اوتيبي|أو تي بي|او تي بي|الويتو بي', 'otp'),
        (r'سي في في|سي في بي', 'cvv'),
        (r'انستا باي|إنستا باي|انستبي', 'انستاباي'),
        (r'الستاشر|ستعشر|سته عشر|ستاشر', '16'),
        (r'اي تي ام|إي تي إم|الاتم|الأتم', 'atm'),
        (r'اس ام اس|إس إم إس', 'sms'),
        (r'بخمسه|بخمسة', 'ب 5'),
        (r'باربعه|بأربعة|باربعة|بأربعه', 'ب 4'),
        (r'ست ارقام|سته ارقام|ستة ارقام', '6 ارقام'),
        (r'تلات ارقام|ثلاث ارقام|ثلاثة ارقام', '3 ارقام'),
        (r'اربع ارقام|أربع ارقام|اربعة ارقام', '4 ارقام'),
    ]
    for pat, rep in replacements:
        t = re.sub(pat, rep, t)
    t = re.sub(r'[\u064B-\u065F\u0670\u0640]', '', t)
    t = re.sub(r'[أإآ]', 'ا', t).replace('ة', 'ه').replace('ى', 'ي')
    return re.sub(r'\s+', ' ', re.sub(r'[،؟؛?!."\'\(\)\-—.,:]', ' ', t).lower()).strip()

def check_regex_0ms(norm_text: str) -> bool:
    if any(w in norm_text for w in ["اوعي", "متديش", "ماتديش", "متشاركش", "لا تشارك", "مبنطلبش", "مش بنطلب"]):
        return False
    if ("صور" in norm_text or "صوره" in norm_text) and any(k in norm_text for k in ["كارت", "فيزا", "بطاقه", "وش وضهر"]):
        return True
    if any(app in norm_text for app in ["اني ديسك", "anydesk", "تيم فيور"]):
        return True
    return False

def explain_scam_reason(norm_text: str) -> str:
    if ("صور" in norm_text or "صوره" in norm_text) and any(k in norm_text for k in ["كارت", "فيزا", "بطاقه", "وش وضهر"]):
        return "طلب تصوير البطاقة البنكية"
    if any(app in norm_text for app in ["اني ديسك", "anydesk", "تيم فيور", "تحكم عن بعد"]):
        return "طلب تحميل برنامج تحكم عن بُعد"
    if any(k in norm_text for k in ["otp", "كود", "رساله", "تفعيل", "تاكيد", "تحقق", "6 ارقام"]):
        return "طلب كود التأكيد السري (OTP)"
    if any(k in norm_text for k in ["الرقم السري", "رقمك السري", "باسورد", "باسوورد", "كلمه السر", "كلمه المرور"]):
        return "طلب الرقم السري أو كلمة المرور"
    if any(k in norm_text for k in ["cvv", "3 ارقام", "في الضهر", "ورا الكارت", "الشريط الابيض"]):
        return "طلب رمز الأمان خلف الكارت (CVV)"
    if any(k in norm_text for k in ["16", "رقم الفيزا", "رقم الكارت", "رقم البطاقه", "تاريخ الانتهاء", "ب 5", "ب 4"]):
        return "طلب بيانات وأرقام بطاقة الفيزا"
    if any(k in norm_text for k in ["نجمه 9", "فودافون كاش", "انستاباي", "حول", "طلب دفع", "رسوم"]):
        return "محاولة استدراج لتحويل أموال"
    return "أسلوب احتيال وضغط نفسي لسرقة بيانات"

def run_onnx(ctx: str, sent: str) -> float:
    enc = nlp_tokenizer(ctx, sent, return_tensors="np", truncation=True, max_length=96)
    logits = nlp_session.run(
        None,
        {k: enc[k].astype(np.int64) for k in ["input_ids", "attention_mask", "token_type_ids"]},
    )[0][0]
    exp_l = np.exp(logits - np.max(logits))
    return float(exp_l[1] / exp_l.sum())

def classify_utterance(text: str, ctx_list: list):
    norm_s = normalize_ar(text)
    if len(norm_s.split()) < 3:
        return None
    t0 = time.perf_counter()
    prev_ctx = " ".join(ctx_list)
    merged = (ctx_list[-1] + " " + norm_s).strip() if len(ctx_list) > 0 else norm_s

    regex_hit = check_regex_0ms(norm_s) or check_regex_0ms(merged)
    if regex_hit:
        prob = 0.99
    else:
        prob = run_onnx(prev_ctx, norm_s)
        if prob < 0.65 and len(ctx_list) > 0 and len(norm_s.split()) <= 10:
            p2 = run_onnx(ctx_list[0] if len(ctx_list) == 2 else "", merged)
            prob = max(prob, p2)

    nlp_ms = (time.perf_counter() - t0) * 1000
    reason = explain_scam_reason(merged if prob >= 0.65 else norm_s) if prob >= 0.65 else ""
    return {
        "text": text,
        "norm": norm_s,
        "prob": round(prob, 4),
        "regex_hit": regex_hit,
        "reason": reason,
        "nlp_ms": round(nlp_ms, 1),
    }

def analyze_audio_file_sync(wav_path: str):
    speech_config = speechsdk.SpeechConfig(subscription=SPEECH_KEY, region=SPEECH_REGION)
    speech_config.speech_recognition_language = "ar-EG"
    audio_config = speechsdk.audio.AudioConfig(filename=wav_path)
    recognizer = speechsdk.SpeechRecognizer(speech_config=speech_config, audio_config=audio_config)

    phrase_list = speechsdk.PhraseListGrammar.from_recognizer(recognizer)
    for phrase in BANKING_PHRASES:
        phrase_list.addPhrase(phrase)

    utterances = []
    done = threading.Event()

    def on_recognized(evt):
        if evt.result.reason == speechsdk.ResultReason.RecognizedSpeech:
            txt = evt.result.text.strip()
            if txt:
                sec = round(evt.result.offset / 10_000_000, 1)
                utterances.append((sec, txt))

    def on_stop(evt):
        done.set()

    recognizer.recognized.connect(on_recognized)
    recognizer.session_stopped.connect(on_stop)
    recognizer.canceled.connect(on_stop)

    t_start = time.perf_counter()
    recognizer.start_continuous_recognition()
    done.wait(timeout=90)
    recognizer.stop_continuous_recognition()
    total_sec = round(time.perf_counter() - t_start, 2)

    ctx_deque = deque(maxlen=2)
    scam_turns = 0
    state = "SAFE"
    timeline = []
    max_prob = 0.0
    top_reason = ""

    for sec, txt in utterances:
        res = classify_utterance(txt, list(ctx_deque))
        if not res:
            continue
        if res["prob"] > max_prob:
            max_prob = res["prob"]
            if res["reason"]:
                top_reason = res["reason"]
        if res["prob"] >= 0.65:
            scam_turns += 1
            if scam_turns >= 2 or res["prob"] >= 0.92 or res["regex_hit"]:
                state = "SCAM_CONFIRMED"
            elif state == "SAFE":
                state = "WARNING"
        ctx_deque.append(res["norm"])
        timeline.append({
            "time_sec": sec,
            "text": res["text"],
            "prob": res["prob"],
            "reason": res["reason"],
            "state": state,
            "nlp_ms": res["nlp_ms"],
        })

    return {
        "state": state,
        "max_prob": round(max_prob, 4),
        "top_reason": top_reason,
        "process_sec": total_sec,
        "timeline": timeline,
    }

app = FastAPI(title="Modrek — AI Banking Fraud Shield")
app.mount("/static", StaticFiles(directory="static"), name="static")

# سجل المستقبلين المتصلين حالياً: {receiver_id: {"name": str, "ws": ws, "busy": bool, "caller_ws": ws}}
receivers = {}

@app.get("/")
async def home():
    return FileResponse("static/index.html")

@app.get("/api/health")
async def health():
    return {"status": "ok", "region": SPEECH_REGION}

@app.get("/api/receivers")
async def list_receivers():
    available = [
        {"id": rid, "name": info["name"]}
        for rid, info in receivers.items()
        if not info.get("busy", False)
    ]
    return {"receivers": available}

@app.post("/api/analyze-audio")
async def analyze_audio_endpoint(file: UploadFile = File(...)):
    uid = uuid.uuid4().hex[:8]
    raw_path = f"/tmp/modrek_in_{uid}"
    wav_path = f"/tmp/modrek_out_{uid}.wav"
    try:
        content = await file.read()
        with open(raw_path, "wb") as f:
            f.write(content)
        subprocess.run(
            ["ffmpeg", "-y", "-i", raw_path, "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", wav_path],
            capture_output=True, check=True
        )
        result = await asyncio.to_thread(analyze_audio_file_sync, wav_path)
        return JSONResponse(result)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)
    finally:
        for p in (raw_path, wav_path):
            if os.path.exists(p):
                os.remove(p)

# 1) WebSocket للمستقبل (يسجل اسمه ويستنى أي مكالمة واردة)
@app.websocket("/ws/receiver/{receiver_id}")
async def receiver_ws(websocket: WebSocket, receiver_id: str, name: str = Query("عميل")):
    await websocket.accept()
    clean_name = name.strip()[:40] or "عميل"
    receivers[receiver_id] = {
        "name": clean_name,
        "ws": websocket,
        "busy": False,
        "caller_ws": None,
    }

    try:
        while True:
            data = await websocket.receive_json()
            mtype = data.get("type")
            rec = receivers.get(receiver_id)
            caller_ws = rec.get("caller_ws") if rec else None

            if mtype == "call_rejected":
                if rec:
                    rec["busy"] = False
                    rec["caller_ws"] = None
                if caller_ws:
                    try:
                        await caller_ws.send_json({"type": "call_rejected", "receiver_name": clean_name})
                    except Exception:
                        pass
                continue

            if caller_ws:
                try:
                    await caller_ws.send_json(data)
                except Exception:
                    pass
    except WebSocketDisconnect:
        rec = receivers.pop(receiver_id, None)
        if rec and rec.get("caller_ws"):
            try:
                await rec["caller_ws"].send_json({"type": "peer_left"})
            except Exception:
                pass

# 2) WebSocket للمتصل (يتصل بمستقبل محدد برقم مصري عشوائي)
@app.websocket("/ws/caller/{target_id}")
async def caller_ws_endpoint(websocket: WebSocket, target_id: str):
    await websocket.accept()
    rec = receivers.get(target_id)
    if not rec or rec.get("busy"):
        await websocket.send_json({"type": "target_unavailable"})
        await websocket.close()
        return

    rec["busy"] = True
    rec["caller_ws"] = websocket

    try:
        while True:
            data = await websocket.receive_json()
            mtype = data.get("type")
            rec = receivers.get(target_id)
            if not rec:
                await websocket.send_json({"type": "peer_left"})
                break

            if mtype == "call_request":
                cnum = (data.get("caller_number") or "010 0000 0000").strip()
                await rec["ws"].send_json({
                    "type": "incoming_call",
                    "caller_number": cnum,
                })
                await websocket.send_json({
                    "type": "ringing",
                    "receiver_name": rec["name"],
                    "caller_number": cnum,
                })
                continue

            await rec["ws"].send_json(data)
    except WebSocketDisconnect:
        rec = receivers.get(target_id)
        if rec and rec.get("caller_ws") == websocket:
            rec["busy"] = False
            rec["caller_ws"] = None
            try:
                await rec["ws"].send_json({"type": "peer_left"})
            except Exception:
                pass

# 3) WebSocket تحليل صوت المتصل فقط (Azure AI Speech ar-EG + MARBERTv2 ONNX)
@app.websocket("/ws/ai/{target_id}/{mode}")
async def ai_ws(websocket: WebSocket, target_id: str, mode: str):
    await websocket.accept()
    loop = asyncio.get_running_loop()
    event_queue = asyncio.Queue()
    ctx_deque = deque(maxlen=2)
    state_box = {"scam_turns": 0, "state": "SAFE", "last_partial_ts": time.perf_counter()}

    audio_format = speechsdk.audio.AudioStreamFormat(samples_per_second=16000, bits_per_sample=16, channels=1)
    push_stream = speechsdk.audio.PushAudioInputStream(stream_format=audio_format)
    audio_config = speechsdk.audio.AudioConfig(stream=push_stream)

    speech_config = speechsdk.SpeechConfig(subscription=SPEECH_KEY, region=SPEECH_REGION)
    speech_config.speech_recognition_language = "ar-EG"
    speech_config.set_property(speechsdk.PropertyId.Speech_SegmentationSilenceTimeoutMs, "500")
    speech_config.set_property(speechsdk.PropertyId.SpeechServiceConnection_EndSilenceTimeoutMs, "500")

    recognizer = speechsdk.SpeechRecognizer(speech_config=speech_config, audio_config=audio_config)
    phrase_list = speechsdk.PhraseListGrammar.from_recognizer(recognizer)
    for phrase in BANKING_PHRASES:
        phrase_list.addPhrase(phrase)

    def on_recognizing(evt):
        txt = evt.result.text.strip()
        if txt:
            state_box["last_partial_ts"] = time.perf_counter()
            loop.call_soon_threadsafe(event_queue.put_nowait, ("partial", txt, time.perf_counter()))

    def on_recognized(evt):
        if evt.result.reason == speechsdk.ResultReason.RecognizedSpeech:
            txt = evt.result.text.strip()
            if txt:
                loop.call_soon_threadsafe(event_queue.put_nowait, ("final", txt, time.perf_counter()))

    recognizer.recognizing.connect(on_recognizing)
    recognizer.recognized.connect(on_recognized)
    recognizer.start_continuous_recognition_async()

    async def worker():
        while True:
            item = await event_queue.get()
            if item is None:
                break
            kind, txt, ts = item
            target_ws = websocket if mode == "solo" else receivers.get(target_id, {}).get("ws")
            if target_ws is None:
                continue

            if kind == "partial":
                try:
                    await target_ws.send_json({"type": "partial", "text": txt})
                except Exception:
                    pass
                continue

            asr_ms = max(120.0, min(650.0, (ts - state_box["last_partial_ts"]) * 1000))
            res = await asyncio.to_thread(classify_utterance, txt, list(ctx_deque))
            if not res:
                continue

            if res["prob"] >= 0.65:
                state_box["scam_turns"] += 1
                if state_box["scam_turns"] >= 2 or res["prob"] >= 0.92 or res["regex_hit"]:
                    state_box["state"] = "SCAM_CONFIRMED"
                elif state_box["state"] == "SAFE":
                    state_box["state"] = "WARNING"

            ctx_deque.append(res["norm"])

            payload = {
                "type": "ai_alert",
                "text": res["text"],
                "prob": res["prob"],
                "reason": res["reason"],
                "regex_hit": res["regex_hit"],
                "state": state_box["state"],
                "asr_ms": round(asr_ms, 1),
                "nlp_ms": res["nlp_ms"],
                "total_ms": round(asr_ms + res["nlp_ms"], 1),
            }
            try:
                await target_ws.send_json(payload)
            except Exception:
                pass

    worker_task = asyncio.create_task(worker())

    try:
        while True:
            raw_pcm = await websocket.receive_bytes()
            push_stream.write(raw_pcm)
    except WebSocketDisconnect:
        pass
    finally:
        try:
            push_stream.close()
            recognizer.stop_continuous_recognition_async()
        except Exception:
            pass
        await event_queue.put(None)
        await worker_task
