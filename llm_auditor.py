from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def load_documents(annotation_file: Path, metrics_file: Path | None) -> tuple[list[str], dict[str, Any]]:
    coco = json.loads(annotation_file.read_text(encoding="utf-8"))
    image_by_id = {item["id"]: item for item in coco.get("images", [])}
    category_by_id = {item["id"]: item["name"] for item in coco.get("categories", [])}
    docs = []
    for ann in coco.get("annotations", []):
        image = image_by_id.get(ann.get("image_id"), {})
        docs.append(json.dumps({"image": image.get("file_name"), "category": category_by_id.get(ann.get("category_id")),
                                "bbox": ann.get("bbox"), "area": ann.get("area"), "score": ann.get("score")}, sort_keys=True))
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


def retrieve(question: str, documents: list[str], top_k: int = 4) -> list[str]:
    if not documents:
        return []
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    matrix = vectorizer.fit_transform(documents)
    scores = cosine_similarity(vectorizer.transform([question]), matrix)[0]
    return [documents[i] for i in np.argsort(scores)[::-1][:top_k]]


def answer(question: str, documents: list[str], coco: dict[str, Any], use_llm: bool = False,
           require_tool_call: bool = False) -> str:
    context = retrieve(question, documents)
    stats = dataset_statistics(coco)
    # Always run the Python analysis tool; it grounds numerical claims in the source JSON.
    if any(term in question.lower() for term in ("small", "tiny", "area", "box", "imbalance", "class", "count", "distribution")):
        tool_result = stats
    else:
        tool_result = {"retrieved_evidence": context}
    if use_llm:
        from openai import OpenAI
        client = OpenAI()
        tools = [{"type": "function", "function": {
            "name": "dataset_statistics", "description": "Compute COCO box-area and category-distribution statistics",
            "parameters": {"type": "object", "properties": {
                "analysis": {"type": "string", "enum": ["small_boxes", "class_distribution"]},
                "min_area_fraction": {"type": "number"}},
                "required": ["analysis", "min_area_fraction"], "additionalProperties": False}}}]
        messages = [
            {"role": "system", "content": "Answer only from retrieved evidence and Python tool results. For numeric dataset health questions, call dataset_statistics before answering. State uncertainty."},
            {"role": "user", "content": f"Question: {question}\nRetrieved evidence: {context}"},
        ]
        tool_trace = []
        response = client.chat.completions.create(
            model="gpt-4o-mini", messages=messages, tools=tools,
            tool_choice={"type": "function", "function": {"name": "dataset_statistics"}} if require_tool_call else "auto",
        )
        # Execute function calls locally and return their results to the model.
        for _ in range(3):
            message = response.choices[0].message
            calls = message.tool_calls or []
            if not calls:
                break
            messages.append({
                "role": "assistant",
                "content": message.content,
                "tool_calls": [{"id": call.id, "type": "function", "function": {
                    "name": call.function.name, "arguments": call.function.arguments}}
                    for call in calls],
            })
            for call in calls:
                args = json.loads(call.function.arguments or "{}")
                result = dataset_statistics(coco, float(args.get("min_area_fraction", 0.001)))
                analysis = args.get("analysis", "small_boxes")
                if analysis == "small_boxes":
                    result = {key: result[key] for key in ("image_count", "annotation_count", "mean_box_area_fraction", "suspicious_small_boxes")}
                else:
                    result = {key: result[key] for key in ("image_count", "category_counts", "imbalance_ratio")}
                tool_trace.append({"scenario": analysis, "arguments": args, "result": result})
                tool_result = result
                messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})
            response = client.chat.completions.create(model="gpt-4o-mini", messages=messages, tools=tools, tool_choice="auto")
        final_text = response.choices[0].message.content or "No natural-language response was returned."
        return f"{final_text}\n\nExecuted tool calls: {json.dumps(tool_trace, indent=2)}\nEvidence: {context}"
    return f"Question: {question}\nTool result: {json.dumps(tool_result, indent=2)}\nRetrieved evidence: {context}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("question", nargs="?", default="")
    p.add_argument("--annotations", type=Path, default=Path("data/annotations.json"))
    p.add_argument("--metrics", type=Path, default=Path("outputs/metrics.json"))
    p.add_argument("--llm", action="store_true", help="Use the configured OpenAI API for natural-language synthesis")
    p.add_argument("--demo", action="store_true", help="Run two distinct dataset-tool scenarios")
    args = p.parse_args()
    docs, coco = load_documents(args.annotations, args.metrics)
    questions = ["Which bounding boxes are suspiciously small?", "Is the class distribution imbalanced?"] if args.demo else [args.question]
    for question in questions:
        print(answer(question, docs, coco, args.llm, require_tool_call=args.demo and args.llm))


if __name__ == "__main__":
    main()
