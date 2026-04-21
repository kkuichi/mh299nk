from preprocess_data import preprocess_data
from preprocess_ann import preprocess_ann
from collections import defaultdict
from datasets import Dataset

import json

def spans_overlap(tok_start, tok_end, ent_start, ent_end):
    # True, ak sa token a entita aspoň čiastočne prekrývajú
    return tok_start < ent_end and tok_end > ent_start


def create_labels(preprocessed_data, preprocessed_ann, label_map):
    
    # Zoskupenie chunkov podľa súborov
    chunks_by_file = defaultdict(list)
    for chunk in preprocessed_data:
        chunks_by_file[chunk["file"]].append(chunk)

    # Spracovanie každého súboru samostatne
    for file_id, chunks in chunks_by_file.items():
        entities = preprocessed_ann.get(file_id, [])

        # Zoradenie entít podľa "start" / dlhšie prvé, aby sa predišlo čiastočnému prepísaniu
        entities = sorted(
            entities,
            key=lambda e: (e["segments"][0][0], -(e["segments"][0][1] - e["segments"][0][0]))
        )

        # Globálny index tokenov pre celý dokument
        global_token_labels = {}    # (start, end) -> label

        # Získanie všetkých tokenov (naprieč chunkmi)
        all_tokens = []
        for chunk in chunks:
            for i, (start, end) in enumerate(chunk["offset_mapping"]):
                if start == 0 and end == 0:
                    continue
                all_tokens.append((start, end))

        # Odstránime duplicity spôsobené prekrývaním chunkov
        all_tokens = sorted(set(all_tokens), key=lambda x: x[0])

        # Inicializácia všetkých tokenov ako "O"
        for tok in all_tokens:
            global_token_labels[tok] = "O"

        # Priradenie BIO značiek tokenom podľa entít
        for ent in entities:
            ent_type = ent["label"]

            for ent_start, ent_end in ent["segments"]:
                # Tokeny úplne vo vnútri rozsahu entity
                ent_tokens = [
                    (s, e) for (s, e) in all_tokens
                    if s < ent_end and e > ent_start
                ]

                if not ent_tokens:
                    continue

                ent_tokens = sorted(ent_tokens, key=lambda x: x[0])

                for idx, tok in enumerate(ent_tokens):
                    if global_token_labels[tok] != "O":
                        continue  # Predídenie prepísaniu už označeného tokenu

                    if idx == 0:
                        global_token_labels[tok] = f"B-{ent_type}"
                    else:
                        global_token_labels[tok] = f"I-{ent_type}"

        # Kopírovanie labelov späť do chunkov
        for chunk in chunks:
            labels = []

            for (start, end) in chunk["offset_mapping"]:
                if start == 0 and end == 0:
                    labels.append(-100)
                else:
                    label_str = global_token_labels.get((start, end), "O")
                    labels.append(label_map[label_str])

            chunk["labels"] = labels


def create_dataset(data_path, tokenizer, label_map_path):

    # Načítanie mapovania label -> id
    with open(label_map_path) as f:
        label_map = json.load(f)["label2id"]

    # Predspracovanie textov aj .ann anotácií
    preprocessed_data = preprocess_data(data_path, tokenizer)
    preprocessed_ann = preprocess_ann(data_path)

    # Doplnenie číselných BIO štítkov k jednotlivým chunkom
    create_labels(preprocessed_data, preprocessed_ann, label_map)

    # Výstup vo formáte HuggingFace Dataset
    return Dataset.from_list(preprocessed_data)