from pathlib import Path

def preprocess_data(data_dir, tokenizer):
    # Výstupný zoznam tokenizačných chunkov pre všetky dokumenty
    processed_data = []

    for path in Path(data_dir).glob("*.txt"):
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()

        # Tokenizácia s prekrývajúcimi sa oknami + offsetmi tokenov
        encoding = tokenizer(
            text,
            return_offsets_mapping=True,
            add_special_tokens=True,
            truncation=True,
            max_length=512,
            stride=128,
            return_overflowing_tokens=True,
        )
        
        for i in range(len(encoding["input_ids"])):
            offsets = encoding["offset_mapping"][i]
            
            if offsets is None or len(offsets) == 0:
                continue

            adjusted_offsets = []
            for token_idx, (start, end) in enumerate(offsets):
                # Špeciálne tokeny (CLS/SEP/PAD) nechávame ako (0, 0)
                if start == 0 and end == 0:
                    adjusted_offsets.append((0, 0))
                else:
                    # Pre overflow chunky berieme globálne char pozície v pôvodnom texte
                    char_span = encoding.token_to_chars(i, token_idx)
                    if char_span:
                        adjusted_offsets.append((char_span.start, char_span.end))
                    else:
                        adjusted_offsets.append((start, end))
            
            processed_data.append({
                "file": path.stem,
                "chunk_index": i,
                "input_ids": encoding["input_ids"][i],
                "offset_mapping": adjusted_offsets,
                "attention_mask": encoding["attention_mask"][i],
            })

        print(f"Processed {path.name}: {len(encoding['input_ids'])} chunks")

    return processed_data