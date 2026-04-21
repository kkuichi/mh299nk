from pathlib import Path

def load_data(data_dir):
    # Načíta surové texty .txt súborov do slovníka podľa ID dokumentu
    texts = {}
    for path in Path(data_dir).glob("*.txt"):
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
            texts[path.stem] = text

    return texts

def tokenize_texts(texts):
    tokenized = {}
    whitespace = {" ", "\n", "\t"}

    for doc_id, text in texts.items():
        # Každý token drží text + char offsety (start, end)
        tokens = []
        i = 0

        while i < len(text):
            c = text[i]

            if c in whitespace:
                i += 1
                continue

            if text.startswith("[**", i):
                # Špeciálne PHI tokeny nechávame ako jeden celok
                start = i
                end = text.find("**]", i)
                end = end + 3 if end != -1 else i + 3
                tokens.append({"text": text[start:end], "start": start, "end": end})
                i = end
                continue

            if c.isalnum():
                start = i
                while i < len(text) and text[i].isalnum():
                    i += 1
                tokens.append({"text": text[start:i], "start": start, "end": i})
                continue

            tokens.append({"text": c, "start": i, "end": i + 1})
            i += 1

        tokenized[doc_id] = tokens

    return tokenized


def match_tokens(annotations, tokenized_texts):
    # Vytvorí BIO štítky pre každý token podľa prekrývania s anotáciami
    labels = {}

    for doc_id, tokens in tokenized_texts.items():
        labels[doc_id] = ["O"] * len(tokens)

        if doc_id not in annotations:
            continue

        for ann in annotations[doc_id]:
            # V prípade viacsegmentovej entity berieme celý rozsah od prvého po posledný segment
            ann_start = ann["segments"][0][0]
            ann_end = ann["segments"][-1][1]
            ann_label = ann["label"]

            first = True
            for i, tok in enumerate(tokens):
                if tok["start"] < ann_end and tok["end"] > ann_start:
                    labels[doc_id][i] = ("B-" if first else "I-") + ann_label
                    first = False

    return labels

def split_into_sentences(tokenized_texts, labels):
    # Jednoduché delenie viet podľa '.' alebo nového riadku
    X, y = [], []

    for txt_id, tokens in tokenized_texts.items():
        sent_tokens, sent_labels = [], []

        for token, label in zip(tokens, labels[txt_id]):
            sent_tokens.append(token["text"])
            sent_labels.append(label)

            if token["text"] in {".", "\n"}:
                X.append(sent_tokens)
                y.append(sent_labels)
                sent_tokens, sent_labels = [], []

        if sent_tokens:
            X.append(sent_tokens)
            y.append(sent_labels)

    return X, y


def normalize_sequences(sequences):
    # Normalizácia tokenov používaná pred vektorizáciou
    out = []
    for seq in sequences:
        norm = []
        for tok in seq:
            if tok.startswith("[**"):
                norm.append("<PHI>")
            elif tok.isdigit():
                norm.append("<NUM>")
            else:
                norm.append(tok.lower())
        out.append(norm)
    return out


def sliding_window(tokens, labels, max_len, stride):
    # Rozseká dlhé sekvencie na prekrývajúce sa okná
    X, y = [], []
    start = 0
    n = len(tokens)

    while start < n:
        end = min(start + max_len, n)
        X.append(tokens[start:end])
        y.append(labels[start:end])

        if end == n:
            break
        start += stride

    return X, y


def build_vocab(sequences):
    # Vytvorenie slovníka token -> id
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for seq in sequences:
        for tok in seq:
            if tok not in vocab:
                vocab[tok] = len(vocab)
    return vocab


def build_label_map(label_sequences):
    # Stabilné mapovanie labelov na id podľa abecedného poradia
    labels = sorted({lab for seq in label_sequences for lab in seq})
    return {lab: i for i, lab in enumerate(labels)}


def build_word2idx(tokenized_docs):
    # Slovník pre LSTM pipeline so špeciálnymi tokenmi
    vocab = {"<PAD>": 0, "<UNK>": 1, "<NUM>": 2, "<PHI>": 3}
    for tokens in tokenized_docs.values():
        for t in tokens:
            w = t["text"]
            # Normalizácia tokenov už pri budovaní slovníka
            if w.startswith("[**"):
                w = "<PHI>"
            elif w.isdigit():
                w = "<NUM>"
            else:
                w = w.lower()
            
            if w not in vocab:
                vocab[w] = len(vocab)
    return vocab


def build_label2idx(label_docs):
    # Label map s rezervovanou nulou pre padding
    labels = set()
    for seq in label_docs.values():
        labels.update(seq)
    label_map = {l: i + 1 for i, l in enumerate(sorted(labels))}
    label_map["<PAD>"] = 0
    return label_map


def prepare_dataset(tokenized, labels, word2idx, label2idx, max_len, stride, pad_sequences):
    # Prevod dokumentov na ID sekvencie + ich rozdelenie do okien
    X_all, y_all = [], []

    for doc_id in tokenized:
        token_ids = []
        for t in tokenized[doc_id]:
            w = t["text"]
            # Rovnaká normalizácia ako pri budovaní slovníka
            if w.startswith("[**"):
                w = "<PHI>"
            elif w.isdigit():
                w = "<NUM>"
            else:
                w = w.lower()
            token_ids.append(word2idx.get(w, word2idx["<UNK>"]))
        
        label_ids = [label2idx[l] for l in labels[doc_id]]

        X_win, y_win = sliding_window(token_ids, label_ids, max_len, stride)
        X_all.extend(X_win)
        y_all.extend(y_win)

    X_pad = pad_sequences(X_all, max_len, padding="post", value=word2idx["<PAD>"])
    y_pad = pad_sequences(y_all, max_len, padding="post", value=label2idx["<PAD>"])

    return X_pad, y_pad


def encode_and_pad(X, y, word2idx, label2idx, max_len, pad_sequences):
    # Pomocná funkcia na kódovanie a doplnenie sekvencií na pevnú dĺžku
    X_ids, y_ids = [], []

    for seq, lab_seq in zip(X, y):
        X_ids.append([word2idx.get(tok, word2idx["<UNK>"]) for tok in seq])
        y_ids.append([label2idx[lab] for lab in lab_seq])

    X_pad = pad_sequences(
        X_ids, maxlen=max_len, padding="post", value=word2idx["<PAD>"]
    )
    y_pad = pad_sequences(
        y_ids, maxlen=max_len, padding="post", value=label2idx["<PAD>"]
    )

    return X_pad, y_pad