"""
BrainBack Model Studio — Backend
FastAPI server: upload, train, eval, stream logs, inference
Run: uvicorn main:app --host 0.0.0.0 --port 8000 --reload
"""

import asyncio
import csv
import io
import json
import logging
import os
import random
import time
import threading
import uuid
from pathlib import Path
from typing import Optional

import torch
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

# ── Lazy imports (only loaded when training actually starts) ──────────────────
# These are imported inside functions to avoid crashing if GPU isn't present

app = FastAPI(title="BrainBack Model Studio")

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger("brainback")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── In-memory job store ───────────────────────────────────────────────────────
jobs: dict[str, dict] = {}          # job_id → job state
job_logs: dict[str, list] = {}      # job_id → list of SSE event dicts
job_events: dict[str, asyncio.Event] = {}

MODELS = {
    "phi3-mini": {
        "label": "Phi-3 Mini (Best for free Colab)",
        "hf_id": "microsoft/Phi-3-mini-4k-instruct",
        "vram_gb": 5.5,
        "params": "3.8B",
    },
    "mistral-7b": {
        "label": "Mistral 7B Instruct (Best accuracy)",
        "hf_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "vram_gb": 9.0,
        "params": "7B",
    },
    "gemma-2b": {
        "label": "Gemma 2B (Fastest training)",
        "hf_id": "google/gemma-2b-it",
        "vram_gb": 4.0,
        "params": "2B",
    },
    "llama-3b": {
        "label": "LLaMA 3.2 3B Instruct (Tiny footprint)",
        "hf_id": "meta-llama/Llama-3.2-3B-Instruct",
        "vram_gb": 4.5,
        "params": "3B",
    },
    "qwen-1.5b": {
        "label": "Qwen 2.5 1.5B (Hidden gem for Q&A)",
        "hf_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "vram_gb": 3.5,
        "params": "1.5B",
    },
}

OUTPUTS_DIR = Path("./model_outputs")
OUTPUTS_DIR.mkdir(exist_ok=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

def parse_csv(content: bytes) -> list[dict]:
    logger.debug("Parsing CSV upload (%d bytes)", len(content))
    text = content.decode("utf-8", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    rows = list(reader)
    if not rows:
        raise ValueError("CSV is empty")
    cols = [c.lower().strip() for c in rows[0].keys()]
    if "question" not in cols or "answer" not in cols:
        raise ValueError("CSV must have 'question' and 'answer' columns")
    clean = []
    for r in rows:
        q = r.get("question", "").strip()
        a = r.get("answer", "").strip()
        if q and a:
            clean.append({"question": q, "answer": a})
    return clean


def split_data(rows: list[dict]):
    logger.debug("Splitting %d rows into train/val/test", len(rows))
    random.shuffle(rows)
    n = len(rows)
    train_end = int(n * 0.8)
    val_end = int(n * 0.9)
    return rows[:train_end], rows[train_end:val_end], rows[val_end:]


def format_prompt(question: str, answer: str = "") -> str:
    prompt = f"### Question:\n{question}\n\n### Answer:\n"
    if answer:
        prompt += answer
    return prompt


def push_event(job_id: str, event_type: str, data: dict):
    if job_id not in job_logs:
        job_logs[job_id] = []
    job_logs[job_id].append({"type": event_type, "data": data, "ts": time.time()})
    if job_id in job_events:
        job_events[job_id].set()
    logger.debug("job=%s event=%s data_keys=%s", job_id, event_type, list(data.keys()))


def gpu_memory_gb() -> float:
    if torch.cuda.is_available():
        return round(torch.cuda.memory_allocated() / 1e9, 2)
    return 0.0


def total_gpu_gb() -> float:
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        return round(props.total_memory / 1e9, 1)
    return 0.0


# ── Training thread ───────────────────────────────────────────────────────────

def run_training(job_id: str):
    job = jobs[job_id]
    model_key = job["model_key"]
    hf_id = MODELS[model_key]["hf_id"]
    train_rows = job["train_rows"]
    val_rows = job["val_rows"]
    test_rows = job["test_rows"]
    epochs = job["epochs"]
    output_dir = OUTPUTS_DIR / job_id

    try:
        logger.info("job=%s training start model=%s hf_id=%s epochs=%s", job_id, model_key, hf_id, epochs)
        push_event(job_id, "log", {"msg": "Loading tokenizer…"})

        from transformers import (
            AutoTokenizer,
            AutoModelForCausalLM,
            TrainingArguments,
            Trainer,
            DataCollatorForLanguageModeling,
        )
        from peft import LoraConfig, get_peft_model, TaskType
        from datasets import Dataset
        import bitsandbytes  # noqa – ensures 4-bit quant is available

        tokenizer = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        push_event(job_id, "log", {"msg": "Loading base model (4-bit QLoRA)…"})
        push_event(job_id, "progress", {"stage": "loading", "pct": 5})

        from transformers import BitsAndBytesConfig
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            hf_id,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
        model.config.use_cache = False

        lora_config = LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        model = get_peft_model(model, lora_config)

        push_event(job_id, "log", {"msg": f"Model loaded · LoRA params: {model.num_parameters(only_trainable=True):,}"})
        push_event(job_id, "progress", {"stage": "ready", "pct": 15})

        # Tokenise datasets
        def tokenise(row):
            text = format_prompt(row["question"], row["answer"]) + tokenizer.eos_token
            out = tokenizer(text, truncation=True, max_length=512, padding="max_length")
            out["labels"] = out["input_ids"].copy()
            return out

        train_ds = Dataset.from_list(train_rows).map(tokenise, remove_columns=["question", "answer"])
        val_ds = Dataset.from_list(val_rows).map(tokenise, remove_columns=["question", "answer"])

        push_event(job_id, "log", {"msg": f"Dataset ready · {len(train_ds)} train · {len(val_ds)} val · {len(test_rows)} test"})

        # Custom callback for live metrics
        from transformers import TrainerCallback

        class LiveCallback(TrainerCallback):
            def __init__(self):
                self.step = 0
                self.total_steps = None

            def on_train_begin(self, args, state, control, **kwargs):
                self.total_steps = state.max_steps

            def on_log(self, args, state, control, logs=None, **kwargs):
                if not logs:
                    return
                loss = logs.get("loss") or logs.get("train_loss")
                val_loss = logs.get("eval_loss")
                step = state.global_step
                pct = 15 + int((step / max(self.total_steps, 1)) * 75)
                elapsed = time.time() - job["started_at"]
                eta = int((elapsed / max(step, 1)) * (self.total_steps - step)) if step else 0
                push_event(job_id, "metrics", {
                    "step": step,
                    "total_steps": self.total_steps,
                    "loss": round(loss, 4) if loss else None,
                    "val_loss": round(val_loss, 4) if val_loss else None,
                    "gpu_used_gb": gpu_memory_gb(),
                    "gpu_total_gb": total_gpu_gb(),
                    "eta_seconds": eta,
                    "pct": pct,
                })

            def on_step_end(self, args, state, control, **kwargs):
                # Emit a lightweight per-step log so the UI can show "each step" progress,
                # even if HF doesn't emit a full log payload on that step.
                if self.total_steps is None:
                    return
                step = state.global_step
                pct = 15 + int((step / max(self.total_steps, 1)) * 75)
                push_event(job_id, "step", {
                    "step": step,
                    "total_steps": self.total_steps,
                    "gpu_used_gb": gpu_memory_gb(),
                    "gpu_total_gb": total_gpu_gb(),
                    "pct": pct,
                })

        training_args = TrainingArguments(
            output_dir=str(output_dir),
            num_train_epochs=epochs,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            warmup_steps=10,
            learning_rate=2e-4,
            fp16=torch.cuda.is_available(),
            logging_steps=1,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            report_to="none",
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            #tokenizer=tokenizer,
            processing_class=tokenizer,
            data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
            callbacks=[LiveCallback()],
        )

        push_event(job_id, "log", {"msg": "Training started…"})
        job["started_at"] = time.time()
        trainer.train()

        push_event(job_id, "log", {"msg": "Training complete. Saving adapter…"})
        model.save_pretrained(str(output_dir))
        tokenizer.save_pretrained(str(output_dir))

        # ── Auto-eval ─────────────────────────────────────────────────────────
        push_event(job_id, "log", {"msg": f"Running eval on {len(test_rows)} held-out questions…"})
        push_event(job_id, "progress", {"stage": "eval", "pct": 92})

        correct = 0
        model.eval()
        for row in test_rows:
            prompt = format_prompt(row["question"])
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=128, do_sample=False)
            generated = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            expected = row["answer"].strip().lower()
            if expected in generated.lower() or generated.lower() in expected:
                correct += 1

        accuracy = round(correct / len(test_rows) * 100, 1)
        push_event(job_id, "eval_result", {
            "accuracy": accuracy,
            "correct": correct,
            "total": len(test_rows),
            "msg": f"Your model answered {correct} out of {len(test_rows)} test questions correctly ({accuracy}%)"
        })

        job["status"] = "done"
        job["adapter_path"] = str(output_dir)
        job["base_tokenizer"] = tokenizer
        job["base_model_hf"] = hf_id
        job["model_obj"] = model

        push_event(job_id, "done", {"msg": "Model is ready! Start chatting below.", "accuracy": accuracy})
        push_event(job_id, "progress", {"stage": "done", "pct": 100})

    except Exception as exc:
        import traceback
        logger.exception("job=%s training failed", job_id)
        push_event(job_id, "error", {"msg": str(exc), "trace": traceback.format_exc()})
        job["status"] = "error"


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/models")
def list_models():
    return MODELS


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    logger.info("Upload received filename=%s content_type=%s", file.filename, file.content_type)
    content = await file.read()
    try:
        rows = parse_csv(content)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {
        "rows": len(rows),
        "preview": rows[:5],
        "split": {
            "train": int(len(rows) * 0.8),
            "val": int(len(rows) * 0.1),
            "test": int(len(rows) * 0.1),
        },
        "raw": rows,  # returned so frontend can store for training
    }


@app.post("/train")
async def train(
    model_key: str = Form(...),
    epochs: int = Form(3),
    rows_json: str = Form(...),
):
    if model_key not in MODELS:
        raise HTTPException(400, "Unknown model")
    rows = json.loads(rows_json)
    if len(rows) < 10:
        raise HTTPException(400, "Need at least 10 Q&A pairs")

    train_rows, val_rows, test_rows = split_data(rows)
    job_id = str(uuid.uuid4())[:8]
    logger.info(
        "Train requested job=%s model=%s epochs=%s rows=%d (train=%d val=%d test=%d)",
        job_id,
        model_key,
        epochs,
        len(rows),
        len(train_rows),
        len(val_rows),
        len(test_rows),
    )

    jobs[job_id] = {
        "status": "running",
        "model_key": model_key,
        "epochs": epochs,
        "train_rows": train_rows,
        "val_rows": val_rows,
        "test_rows": test_rows,
        "started_at": time.time(),
    }
    job_logs[job_id] = []
    job_events[job_id] = asyncio.Event()

    thread = threading.Thread(target=run_training, args=(job_id,), daemon=True)
    thread.start()

    return {"job_id": job_id}


@app.get("/stream/{job_id}")
async def stream(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "Job not found")
    logger.debug("SSE stream connected job=%s", job_id)

    async def event_generator():
        sent = 0
        while True:
            logs = job_logs.get(job_id, [])
            while sent < len(logs):
                ev = logs[sent]
                yield f"data: {json.dumps(ev)}\n\n"
                sent += 1
            if jobs[job_id]["status"] in ("done", "error"):
                break
            await asyncio.sleep(0.3)

    return StreamingResponse(event_generator(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/job/{job_id}")
def job_status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "Job not found")
    j = jobs[job_id]
    return {"status": j["status"], "model_key": j["model_key"]}


class ChatRequest(BaseModel):
    job_id: str
    question: str
    use_finetuned: bool = True


@app.post("/chat")
async def chat(req: ChatRequest):
    job = jobs.get(req.job_id)
    if not job or job["status"] != "done":
        raise HTTPException(400, "Model not ready")

    model = job["model_obj"]
    tokenizer = job["base_tokenizer"]
    prompt = format_prompt(req.question)
    logger.info("Chat request job=%s use_finetuned=%s q_len=%d", req.job_id, req.use_finetuned, len(req.question))

    adapter_ctx = None
    if not req.use_finetuned:
        # Disable LoRA for base model response (PEFT API differs by version)
        if hasattr(model, "disable_adapter"):
            adapter_ctx = model.disable_adapter()
            adapter_ctx.__enter__()
        elif hasattr(model, "set_adapter"):
            # Best-effort fallback: some models support switching adapters by name.
            # If we can't, we'll just run with the current adapter.
            try:
                model.set_adapter(None)
            except Exception:
                adapter_ctx = None

    try:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
            )
        answer = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    finally:
        if adapter_ctx is not None:
            adapter_ctx.__exit__(None, None, None)

    return {"answer": answer, "model": "base" if not req.use_finetuned else "finetuned"}
