from create_dataset import create_dataset
from transformers import BertTokenizerFast, AutoTokenizer
import json
import numpy as np


# Pretypovanie numpy typov na Python typy
def _sanitize_value(v):
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


def save_jsonl_from_dataset(dataset, out_path):
    # Uloží HF dataset po riadkoch ako JSONL
    with open(out_path, "w", encoding="utf-8") as f:
        for item in dataset:
            # Záznam je slovník; prevedenie hodnoty na JSON-kompatibilné typy
            sanitized = {}
            for k, v in item.items():
                if isinstance(v, list):
                    sanitized[k] = [_sanitize_value(x) for x in v]
                else:
                    sanitized[k] = _sanitize_value(v)

            json.dump(sanitized, f, ensure_ascii=False)
            f.write("\n")


def main():
    bert = "FacebookAI/xlm-roberta-large"                     # model pre tokenizáciu
    tokenizer = BertTokenizerFast.from_pretrained(bert)       # načítanie tokenizera

    # AutoTokenizer funguje univerzálne aj pre XLM-R modely
    tokenizer = AutoTokenizer.from_pretrained(bert)

    # Vytvorenie trénovacieho a testovacieho datasetu
    train = create_dataset("../_data/train_1/", tokenizer, "../labels.json")
    test = create_dataset("../_data/gold_standard_test/", tokenizer, "../labels.json")

    safe_name = bert.replace("/", "_")
    save_jsonl_from_dataset(train, f"{safe_name}_train.jsonl")
    save_jsonl_from_dataset(test, f"{safe_name}_test.jsonl")
    
    print(f"Saved {safe_name}_train.jsonl and {safe_name}_test.jsonl")

if __name__ == "__main__":
    main()
