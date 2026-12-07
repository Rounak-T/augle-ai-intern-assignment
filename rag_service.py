from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from feedback_learning import load_json, load_training_coco
from llm_auditor import dataset_statistics, load_local_env


_CACHE: dict[str, Any] = {"signature": None, "vectorizer": None, "matrix": None, "documents": []}


def list_procedures(procedure_dir: Path) -> list[dict[str, str]]:
    result = []
    if not procedure_dir.exists():
        return result
    for path in sorted(procedure_dir.glob("*.md")):
        sections = split_procedure(path)
        result.extend({"source": item["source"], "title": item["title"],
                       "preview": item["text"][:220]} for item in sections)
    return result


def split_procedure(path: Path) -> list[dict[str, str]]:
    text = path.read_text(encoding="utf-8")
    current = path.stem.replace("-", " ").title()
    chunks: list[dict[str, str]] = []
    buffer: list[str] = []
    for line in text.splitlines():
        if line.startswith("## "):
            if buffer:
                body = " ".join(part.strip() for part in buffer if part.strip())
                if body:
                    chunks.append({"source": f"{path.name}#{current}", "title": current, "text": body})
            current = line[3:].strip()
            buffer = []
        elif not line.startswith("# "):
            buffer.append(line)
    if buffer:
        body = " ".join(part.strip() for part in buffer if part.strip())
        if body:
            chunks.append({"source": f"{path.name}#{current}", "title": current, "text": body})
    return chunks


def load_inspections(database: Path) -> list[dict[str, Any]]:
    if not database.exists():
        return []
    connection: sqlite3.Connection | None = None
    try:
        connection = sqlite3.connect(database)
        connection.row_factory = sqlite3.Row
        rows = connection.execute("SELECT * FROM inspections ORDER BY id DESC LIMIT 500").fetchall()
        return [dict(row) for row in rows]
    except sqlite3.Error:
        return []
    finally:
        if connection is not None:
            connection.close()


def build_documents(
    root: Path, annotation_file: Path, feedback_db: Path, history_db: Path,
    registry: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    coco = load_training_coco(annotation_file, registry)
    category_names = {int(item["id"]): item["name"] for item in coco.get("categories", [])}
    images = {int(item["id"]): item for item in coco.get("images", [])}
    annotations_by_image: dict[int, list[dict[str, Any]]] = {}
    for annotation in coco.get("annotations", []):
        annotations_by_image.setdefault(int(annotation["image_id"]), []).append(annotation)
    docs: list[dict[str, Any]] = []
    for image_id, image in images.items():
        annotations = annotations_by_image.get(image_id, [])
        labels = [category_names.get(int(item["category_id"]), "unknown") for item in annotations]
        boxes = []
        for annotation in annotations:
            x, y, width, height = annotation.get("bbox", [0, 0, 0, 0])
            fraction = float(width) * float(height) / max(
                int(image.get("width", 0)) * int(image.get("height", 0)), 1
            )
            boxes.append({"category": category_names.get(int(annotation["category_id"]), "unknown"),
                          "bbox": annotation.get("bbox"), "area_fraction": round(fraction, 5),
                          "annotation_id": int(annotation["id"])})
        docs.append({
            "source": f"COCO image {image.get('file_name')} (image_id={image_id})",
            "kind": "annotation",
            "text": (f"Image {image.get('file_name')} has labels {', '.join(labels) or 'none'}. "
                     f"Source {image.get('source_page', 'operator upload')}; "
                     f"license {image.get('license_name', 'not recorded')}. "
                     f"Object boxes: {json.dumps(boxes)}"),
            "image_id": image_id,
        })
    procedure_dir = root / "knowledge" / "procedures"
    for procedure in procedure_dir.glob("*.md") if procedure_dir.exists() else []:
        docs.extend({"source": section["source"], "kind": "procedure", "text": section["text"]}
                    for section in split_procedure(procedure))
    for row in load_inspections(history_db):
        label = row.get("feedback_category_id")
        correction = category_names.get(int(label), "unknown") if label is not None else "not reviewed"
        docs.append({
            "source": f"Inspection #{row['id']} · {row['created_at']}",
            "kind": "inspection",
            "text": (f"Inspection {row['id']} in workcell {row['workcell']} classified "
                     f"{row['predicted_category']} at confidence {float(row['confidence']):.3f}; "
                     f"status {row['status']}; operator correction {correction}; "
                     f"reviewer {row.get('reviewer') or 'none'}; note {row.get('feedback_note') or 'none'}; "
                     f"model version {row['model_version']}; image {row['file_name']}."),
            "inspection_id": int(row["id"]),
        })
    metrics_path = registry.parent / "metrics.json"
    if not metrics_path.exists():
        metrics_path = root / "outputs" / "highres_training" / "metrics.json"
    if metrics_path.exists():
        for item in load_json(metrics_path):
            docs.append({"source": f"Training metrics · epoch {item.get('epoch')}",
                         "kind": "metric", "text": json.dumps(item, sort_keys=True)})
    stats = dataset_statistics(coco)
    docs.append({"source": "COCO dataset summary", "kind": "summary",
                 "text": "Dataset statistics " + json.dumps(stats, sort_keys=True)})
    return docs, coco


def retrieve(question: str, documents: list[dict[str, Any]], top_k: int = 5) -> list[dict[str, Any]]:
    if not documents:
        return []
    signature = hashlib.sha256(
        "\n".join(item["source"] + item["text"] for item in documents).encode("utf-8")
    ).hexdigest()
    if _CACHE["signature"] != signature:
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        matrix = vectorizer.fit_transform([item["text"] for item in documents])
        _CACHE.update(signature=signature, vectorizer=vectorizer, matrix=matrix, documents=documents)
    expanded = question.lower()
    if any(term in expanded for term in ("review", "uncertain", "low confidence", "queue")):
        expanded += " review operator feedback confidence classified status"
    if any(term in expanded for term in ("procedure", "how do", "what should", "step")):
        expanded += " SOP operator review uncertain crop model update promotion"
    vectorizer, matrix = _CACHE["vectorizer"], _CACHE["matrix"]
    scores = cosine_similarity(vectorizer.transform([expanded]), matrix)[0]
    ranked = np.argsort(scores)[::-1]
    return [dict(documents[index], relevance=float(scores[index])) for index in ranked[:top_k]
            if scores[index] > 0]


def inspection_summary(database: Path) -> dict[str, Any]:
    rows = load_inspections(database)
    by_status: dict[str, int] = {}
    by_workcell: dict[str, int] = {}
    by_category: dict[str, int] = {}
    for row in rows:
        by_status[row["status"]] = by_status.get(row["status"], 0) + 1
        by_workcell[row["workcell"]] = by_workcell.get(row["workcell"], 0) + 1
        by_category[row["predicted_category"]] = by_category.get(row["predicted_category"], 0) + 1
    return {"tool": "inspection_summary", "inspection_count": len(rows),
            "status_counts": by_status, "workcell_counts": by_workcell,
            "predicted_category_counts": by_category,
            "mean_confidence": round(float(np.mean([r["confidence"] for r in rows])), 4) if rows else None}


def call_python_tools(question: str, coco: dict[str, Any], history_db: Path) -> list[dict[str, Any]]:
    q = question.lower()
    tools: list[dict[str, Any]] = []
    match = re.search(r"\binspection\s*#?\s*(\d+)\b", q)
    if match:
        inspection_id = int(match.group(1))
        rows = load_inspections(history_db)
        row = next((item for item in rows if int(item["id"]) == inspection_id), None)
        tools.append({"tool": "get_inspection", "result": row or {"error": "not found", "id": inspection_id}})
    if any(term in q for term in ("how many", "count", "trend", "distribution", "review queue", "workcell")):
        tools.append(inspection_summary(history_db))
    if any(term in q for term in ("dataset", "annotation", "category", "class", "bounding box", "boxes")):
        tools.append({"tool": "dataset_statistics", "result": dataset_statistics(coco)})
    return tools


def synthesize_with_gemini(question: str, evidence: list[dict[str, Any]], tools: list[dict[str, Any]]) -> str:
    load_local_env()
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Gemini was requested but GEMINI_API_KEY is not configured")
    model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash-lite")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    prompt = {
        "systemInstruction": {"parts": [{"text": (
            "You are an industrial inspection assistant for a demonstration system. "
            "Use only the supplied evidence and Python tool results. Do not claim the system controls "
            "or certifies real machinery. Cite evidence with its [source] identifier and state when evidence is insufficient."
        )}]},
        "contents": [{"role": "user", "parts": [{"text": json.dumps({
            "question": question, "retrieved_sources": evidence, "python_tools": tools,
        }, ensure_ascii=False)}]}],
        "generationConfig": {"temperature": 0, "maxOutputTokens": 600},
    }
    try:
        response = requests.post(url, headers={"x-goog-api-key": api_key}, json=prompt, timeout=(10, 45))
    except requests.RequestException as exc:
        raise RuntimeError(f"Gemini request failed: {exc}") from exc
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        try:
            detail = response.json().get("error", {}).get("message", response.text)
        except ValueError:
            detail = response.text
        raise RuntimeError(f"Gemini HTTP {response.status_code}: {detail}") from exc
    parts = response.json().get("candidates", [{}])[0].get("content", {}).get("parts", [])
    text = "\n".join(part["text"] for part in parts if "text" in part)
    return text or "The model returned no text."


def answer_query(
    question: str, root: Path, annotation_file: Path, feedback_db: Path,
    history_db: Path, registry: Path, use_llm: bool = False,
) -> dict[str, Any]:
    documents, coco = build_documents(root, annotation_file, feedback_db, history_db, registry)
    evidence = retrieve(question, documents)
    tools = call_python_tools(question, coco, history_db)
    if use_llm:
        answer = synthesize_with_gemini(question, evidence, tools)
    elif tools:
        lines = []
        for tool in tools:
            result = tool.get("result", tool)
            if tool.get("tool") == "inspection_summary":
                lines.append(
                    f"There are {result['inspection_count']} recorded inspections. "
                    f"Statuses: {json.dumps(result['status_counts'])}; "
                    f"workcells: {json.dumps(result['workcell_counts'])}; "
                    f"predicted classes: {json.dumps(result['predicted_category_counts'])}."
                )
            elif tool.get("tool") == "dataset_statistics":
                lines.append(
                    f"The COCO set contains {result['image_count']} images and "
                    f"{result['annotation_count']} annotations. Category counts: "
                    f"{json.dumps(result['category_counts'])}; imbalance ratio: "
                    f"{result['imbalance_ratio']:.2f}:1."
                )
            elif tool.get("tool") == "get_inspection":
                if result.get("error"):
                    lines.append(f"Inspection #{result['id']} was not found in the run history.")
                else:
                    lines.append(
                        f"Inspection #{result['id']} predicted {result['predicted_category']} "
                        f"at {float(result['confidence']):.1%} confidence; current status is "
                        f"{result['status']}. The recorded operator correction is "
                        f"{result.get('feedback_category_id') or 'not reviewed yet'}."
                    )
        answer = " ".join(lines) or "Python analysis completed; see the structured tool results and cited evidence."
    elif evidence:
        answer = "I found relevant procedure and project records. Use the cited evidence below to guide the next review step."
    else:
        answer = "I could not find supporting project evidence for that question. Try asking about an inspection ID, review queue, dataset category, or procedure."
    return {
        "question": question, "answer": answer,
        "evidence": [{"source": item["source"], "kind": item["kind"],
                      "excerpt": item["text"][:700], "relevance": round(item["relevance"], 4)}
                     for item in evidence],
        "tools": tools, "mode": "gemini" if use_llm else "local",
    }
