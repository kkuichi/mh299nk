from pathlib import Path

def preprocess_ann(data_dir):
    # Slovník: názov súboru -> zoznam entít z .ann
    entities = {}

    # Spracujeme všetky BRAT anotácie v adresári
    for path in Path(data_dir).glob("*.ann"):
        file_entities = []

        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                # Berieme iba textové entity (riadky začínajúce na T)
                if not line.startswith("T"):
                    continue

                parts = line.strip().split("\t")
                entity_id = parts[0]
                meta = parts[1]
                entity_text = parts[2]

                meta_parts = meta.split()
                entity_type = meta_parts[0]
                coord_str = " ".join(meta_parts[1:])

                segments = []
                # Podpora viacsegmentových entít (formát: start end; start end)
                for seg in coord_str.split(";"):
                    nums = seg.strip().split()
                    if len(nums) >= 2:
                        start = int(nums[0])
                        end = int(nums[1])
                        segments.append((start, end))

                file_entities.append({
                    "id": entity_id,
                    "label": entity_type,
                    "segments": segments,
                    "text": entity_text
                })

        entities[path.stem] = file_entities

    # Krátka kontrolná informácia o rozsahu načítaných dát
    print(f"Preprocessed {len(entities)} .ann files from {data_dir}")

    return entities
