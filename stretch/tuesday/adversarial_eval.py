import json
import os
import sys

import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from lab import build_qa_pipeline, evaluate_qa, get_qa_model_name


def evaluate_adversarial(qa, df: pd.DataFrame) -> dict:
    result = evaluate_qa(qa, df)

    predictions_df = pd.DataFrame(result["predictions"])
    predictions_df["pattern_tag"] = df["pattern_tag"].astype(str).values

    per_pattern = {}

    for tag, group in predictions_df.groupby("pattern_tag"):
        n = len(group)
        em = float(group["em"].mean()) if n else 0.0
        f1 = float(group["f1"].mean()) if n else 0.0

        per_pattern[tag] = {
            "em": em,
            "f1": f1,
            "n": int(n),
        }

    result["per_pattern"] = per_pattern
    result["predictions"] = predictions_df.to_dict(orient="records")

    return result


def main() -> None:
    data_path = "adversarial_set.csv"

    df = pd.read_csv(data_path)

    required = {"qid", "question", "context", "gold_answer", "pattern_tag"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"{data_path} is missing required columns: {missing}")

    for _, row in df.iterrows():
        gold_answer = str(row["gold_answer"])
        context = str(row["context"])

        if gold_answer not in context:
            raise ValueError(
                f"Gold answer is not extractable for qid={row['qid']}: {gold_answer}"
            )

    model_name = get_qa_model_name()
    qa = build_qa_pipeline(model_name)

    result = evaluate_adversarial(qa, df)

    predictions_df = pd.DataFrame(result["predictions"])
    predictions_df.to_csv("adversarial_predictions.csv", index=False)

    metrics = {
        "em": result["em"],
        "f1": result["f1"],
        "n": result["n"],
        "model": model_name,
        "per_pattern": result["per_pattern"],
    }

    with open("adversarial_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Adversarial EM = {result['em']:.4f}")
    print(f"Adversarial F1 = {result['f1']:.4f}")
    print(f"n = {result['n']}")
    print(json.dumps(result["per_pattern"], indent=2))


if __name__ == "__main__":
    main()