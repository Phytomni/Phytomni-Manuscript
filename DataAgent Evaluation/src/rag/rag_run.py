"""Retrieve and format the optional knowledge context."""

import json

import pandas as pd
from tqdm import tqdm

from utils import EvaluationError, post


def format_search_result(message):
    data = pd.DataFrame(message["doc_list"])
    data["score"] = data["score"].astype(float)
    ordered = data.sort_values(by="score", ascending=False, ignore_index=True)
    return "".join(f'[{i}]title: {row["subtitle"]} \n content:{row["content"]}\n'
                   for i, row in ordered.head(6).iterrows())


def get_rag(questions, folder, config):
    folder.mkdir(parents=True, exist_ok=True)
    contexts = []
    for i, question in tqdm(questions.items(), total=len(questions), desc="Process RAG"):
        path = folder / f"{i}.txt"
        try:
            if path.exists():
                message = json.loads(path.read_text(encoding="utf-8-sig"))
            else:
                body = {"repo_id": config["RAG_REPO_ID"], "content": question, "page_num": 1, "page_size": 30}
                response = post(config["RAG_URL"], body, config)
                response.raise_for_status()
                message = response.json()
                path.write_text(json.dumps(message), encoding="utf-8-sig")
            contexts.append(format_search_result(message))
        except EvaluationError:
            raise
        except Exception:
            contexts.append("Failure")
    return contexts
