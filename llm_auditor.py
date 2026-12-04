from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import requests
from joblib import dump, load
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def load_local_env(path: Path | None = None) -> None:

    env_path = path or Path(__file__).with_name(".env")
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        name = name.strip()
        value = value.strip().strip("\"'")
        if name:
            os.environ[name] = value


def load_documents(annotation_file: Path, metrics_file: Path | None) -> tuple[list[str], dict[str, Any]]:
    coco = json.loads(annotation_file.read_text(encoding="utf-8"))
    category_by_id = {item["id"]: item["name"] for item in coco.get("categories", [])}
    annotations_by_image: dict[int, list[dict[str, Any]]] = {}
    for ann in coco.get("annotations", []):
        annotations_by_image.setdefault(ann.get("image_id"), []).append({
            "category": category_by_id.get(ann.get("category_id")),
            "bbox": ann.get("bbox"), "area": ann.get("area"), "score": ann.get("score"),
        })
    docs = []
    for image in coco.get("images", []):
        annotations = annotations_by_image.get(image["id"], [])
        width, height = image.get("width", 0), image.get("height", 0)
        for annotation in annotations:
            box = annotation.get("bbox") or [0, 0, 0, 0]
            fraction = box[2] * box[3] / max(width * height, 1)
            annotation["area_fraction"] = round(fraction, 6)
        semantic_terms = "image object detection bounding box bbox rectangle area fraction dimensions"
        if not annotations:
            semantic_terms += " no detections empty annotations"
        if any(item["area_fraction"] < 0.001 for item in annotations):
            semantic_terms += " small tiny suspicious boxes"
        docs.append(json.dumps({
            "image": {key: image.get(key) for key in ("file_name", "width", "height", "source_page")},
            "annotations": annotations,
            "annotation_count": len(annotations),
            "search_terms": semantic_terms,
        }, sort_keys=True))
    category_counts = {name: 0 for name in category_by_id.values()}
    for annotation in coco.get("annotations", []):
        name = category_by_id.get(annotation.get("category_id"), "unknown")
        category_counts[name] = category_counts.get(name, 0) + 1
    docs.append(json.dumps({
        "dataset_category_distribution": category_counts,
        "search_terms": "class category label count frequency imbalance distribution dataset summary",
    }, sort_keys=True))
    if metrics_file and metrics_file.exists():
        metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        docs.extend(json.dumps({"training_metric": item}, sort_keys=True) for item in metrics)
    return docs, coco


def dataset_statistics(coco: dict[str, Any], min_area_fraction: float = 0.001) -> dict[str, Any]:
    categories = {item["id"]: item["name"] for item in coco.get("categories", [])}
    images = {item["id"]: item for item in coco.get("images", [])}
    counts = {name: 0 for name in categories.values()}
    suspicious = []
    areas = []
    for ann in coco.get("annotations", []):
        x, y, width, height = ann["bbox"]
        meta = images.get(ann["image_id"], {})
        fraction = width * height / max(meta.get("width", 0) * meta.get("height", 0), 1)
        name = categories.get(ann["category_id"], "unknown")
        counts[name] = counts.get(name, 0) + 1
        areas.append(fraction)
        if fraction < min_area_fraction:
            suspicious.append({"annotation_id": ann["id"], "image": meta.get("file_name"), "category": name,
                               "area_fraction": round(fraction, 6)})
    return {"image_count": len(images), "annotation_count": len(coco.get("annotations", [])),
            "category_counts": counts, "imbalance_ratio": max(counts.values(), default=0) / max(min(counts.values(), default=0), 1),
            "mean_box_area_fraction": float(np.mean(areas)) if areas else 0.0,
            "suspicious_small_boxes": suspicious[:100]}


def build_vector_store(documents: list[str]) -> dict[str, Any]:
    if not documents:
        return {"documents": [], "vectorizer": None, "matrix": None}
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    matrix = vectorizer.fit_transform(documents)
    return {"documents": documents, "vectorizer": vectorizer, "matrix": matrix}


def retrieve(question: str, vector_store: dict[str, Any], top_k: int = 4) -> list[str]:
    documents = vector_store["documents"]
    vectorizer, matrix = vector_store["vectorizer"], vector_store["matrix"]
    if not documents or vectorizer is None or matrix is None:
        return []
    query = question.lower()
    class_question = any(term in query for term in ("class", "category", "distribution", "imbalance", "count"))
    box_question = any(term in query for term in ("box", "bbox", "small", "tiny", "area", "annotation"))
    small_box_question = any(term in query for term in ("small", "tiny", "suspicious"))
    if class_question:
        query += " class category label count frequency imbalance distribution dataset summary"
    if box_question:
        query += " object detection bounding box bbox rectangle area fraction dimensions small tiny suspicious"
    scores = cosine_similarity(vectorizer.transform([query]), matrix)[0]
    ranked = np.argsort(scores)[::-1]
    if small_box_question:
        annotated = []
        for index, document in enumerate(documents):
            record = json.loads(document)
            annotations = record.get("annotations", [])
            if annotations:
                smallest = min(item.get("area_fraction", 1.0) for item in annotations)
                annotated.append((smallest, -scores[index], document))
        annotated.sort()
        return [document for _, _, document in annotated[:top_k]]
    results = []
    for index in ranked:
        if scores[index] <= 0:
            continue
        document = documents[index]
        record = json.loads(document)
        if box_question and record.get("annotation_count") == 0:
            continue
        results.append(document)
        if len(results) == top_k:
            break
    return results


def answer(question: str, vector_store: dict[str, Any], coco: dict[str, Any], use_llm: bool = False,
           require_tool_call: bool = False) -> str:
    context = retrieve(question, vector_store)
    threshold_match = re.search(r"(?:less than|under|below)\s+(\d+(?:\.\d+)?)\s*(?:%|percent)", question.lower())
    min_area_fraction = float(threshold_match.group(1)) / 100 if threshold_match else 0.001
    stats = dataset_statistics(coco, min_area_fraction)
    # Always run the Python analysis tool; it grounds numerical claims in the source JSON.
    if any(term in question.lower() for term in ("small", "tiny", "area", "box", "imbalance", "class", "count", "distribution")):
        tool_result = stats
    else:
        tool_result = {"retrieved_evidence": context}
    if use_llm:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("Set GEMINI_API_KEY in this terminal before using --llm.")
        model = os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite")
        endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        tool = {"name": "dataset_statistics",
                "description": "Compute COCO box-area and category-distribution statistics from the annotation JSON.",
                "parameters": {"type": "OBJECT", "properties": {
                    "analysis": {"type": "STRING", "enum": ["small_boxes", "class_distribution"]},
                    "min_area_fraction": {"type": "NUMBER"}}, "required": ["analysis"]}}
        contents = [{"role": "user", "parts": [{"text": f"Question: {question}\nRetrieved evidence: {context}"}]}]
        function_calling_config = {"mode": "ANY" if require_tool_call else "AUTO"}
        if require_tool_call:
            function_calling_config["allowedFunctionNames"] = ["dataset_statistics"]
        payload = {"systemInstruction": {"parts": [{"text": "Answer using retrieved evidence and the Python tool result. For numeric dataset health questions, call dataset_statistics before answering. State uncertainty."}]},
                   "contents": contents,
                   "tools": [{"functionDeclarations": [tool]}],
                   "generationConfig": {"temperature": 0, "maxOutputTokens": 512},
                   "toolConfig": {"functionCallingConfig": function_calling_config}}
        tool_trace = []
        for _ in range(3):
            fallback_models = ["gemini-3.8-flash", "gemini-2.5-flash-lite"]
            models_to_try = [model] + [item for item in fallback_models if item != model]
            response = None
            last_error = None
            for model_index, candidate_model in enumerate(models_to_try):
                endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{candidate_model}:generateContent"
                try:
                    response = requests.post(endpoint, headers={"x-goog-api-key": api_key}, json=payload, timeout=(10, 120))
                except requests.exceptions.Timeout as exc:
                    last_error = exc
                    if model_index < len(models_to_try) - 1:
                        print(f"{candidate_model} timed out; trying {models_to_try[model_index + 1]}.", flush=True)
                        continue
                    raise RuntimeError(f"Gemini models timed out: {', '.join(models_to_try)}") from exc
                except requests.exceptions.RequestException as exc:
                    raise RuntimeError(f"Gemini request failed: {exc}") from exc
                if response.status_code == 503 and model_index < len(models_to_try) - 1:
                    print(f"{candidate_model} is busy; trying {models_to_try[model_index + 1]}.", flush=True)
                    continue
                model = candidate_model
                break
            if response is None:
                raise RuntimeError(f"Gemini request failed: {last_error}")
            try:
                response.raise_for_status()
            except requests.exceptions.HTTPError as exc:
                try:
                    detail = response.json().get("error", {}).get("message", response.text)
                except ValueError:
                    detail = response.text
                raise RuntimeError(f"Gemini API returned HTTP {response.status_code}: {detail}") from exc
            body = response.json()
            candidates = body.get("candidates", [])
            if not candidates:
                raise RuntimeError(f"Gemini returned no candidate: {body.get('promptFeedback', {})}")
            candidate_content = candidates[0].get("content", {})
            parts = candidate_content.get("parts", [])
            calls = [part["functionCall"] for part in parts if "functionCall" in part]
            if not calls:
                final_text = "\n".join(part["text"] for part in parts if "text" in part)
                break
            contents.append(candidate_content)
            function_responses = []
            for call in calls:
                args = call.get("args", {})
                result = dataset_statistics(coco, float(args.get("min_area_fraction", 0.001)))
                analysis = args.get("analysis", "small_boxes")
                if analysis == "small_boxes":
                    result = {key: result[key] for key in ("image_count", "annotation_count", "mean_box_area_fraction", "suspicious_small_boxes")}
                else:
                    result = {key: result[key] for key in ("image_count", "category_counts", "imbalance_ratio")}
                tool_trace.append({"scenario": analysis, "arguments": args, "result": result})
                tool_result = result
                function_responses.append({"functionResponse": {"name": call["name"], "response": result}})
            contents.append({"role": "user", "parts": function_responses})
            payload["toolConfig"]["functionCallingConfig"] = {"mode": "AUTO"}
        else:
            final_text = "Gemini reached the maximum number of tool-call turns without a final answer."
        if require_tool_call and not tool_trace:
            raise RuntimeError("Gemini did not call the required dataset_statistics function.")
        return f"{final_text or 'No natural-language response was returned.'}\n\nExecuted tool calls: {json.dumps(tool_trace, indent=2)}\nEvidence: {context}"
    return f"Question: {question}\nTool result: {json.dumps(tool_result, indent=2)}\nRetrieved evidence: {context}"


def main() -> None:
    load_local_env()
    p = argparse.ArgumentParser()
    p.add_argument("question", nargs="?", default="")
    p.add_argument("--annotations", type=Path, default=Path("data/annotations.json"))
    p.add_argument("--metrics", type=Path, default=Path("outputs/metrics.json"))
    p.add_argument("--index", type=Path, default=Path("outputs/auditor_index.joblib"))
    p.add_argument("--llm", action="store_true", help="Use the Gemini API for natural-language synthesis and tool calling")
    p.add_argument("--demo", action="store_true", help="Run two distinct dataset-tool scenarios")
    args = p.parse_args()
    docs, coco = load_documents(args.annotations, args.metrics)
    args.index.parent.mkdir(parents=True, exist_ok=True)
    if args.index.exists():
        vector_store = load(args.index)
        if vector_store.get("documents") != docs:
            vector_store = build_vector_store(docs)
            dump(vector_store, args.index)
    else:
        vector_store = build_vector_store(docs)
        dump(vector_store, args.index)
    print(f"Using local TF-IDF vector index: {args.index}")
    questions = ["Which bounding boxes cover less than 20% of their image area?", "Is the class distribution imbalanced?"] if args.demo else [args.question]
    for question in questions:
        print(answer(question, vector_store, coco, args.llm, require_tool_call=args.demo and args.llm))


if __name__ == "__main__":
    main()
