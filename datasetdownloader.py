#this code is AI anddd i dont use this code already
import os
import io
import json
import shutil
from PIL import Image as PILImage

HF_TOKEN = "..."

if HF_TOKEN and "BURAYA" not in HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN

import pyarrow.parquet as pq
from tqdm import tqdm
from huggingface_hub import HfApi, hf_hub_download

# Kayıt dizinleri
BASE_DIR = r"D:\UltraSightRawDataset"
IMAGES_DIR = os.path.join(BASE_DIR, "images")
TEMP_PARQUET_DIR = os.path.join(BASE_DIR, "_temp_parquet")
LABELS_TXT_PATH = os.path.join(BASE_DIR, "labels.txt")
CLASSIDS_JSON_PATH = os.path.join(BASE_DIR, "classids.json")

os.makedirs(IMAGES_DIR, exist_ok=True)
os.makedirs(TEMP_PARQUET_DIR, exist_ok=True)

# Hedef: Toplam 90.000 saf COCO görseli
COCO_TARGET = 90000
REPO_ID = "detection-datasets/coco"
TOTAL_COCO_TRAIN_IMAGES = 117266

SYNONYMS = {
    "pedestrian": "person",
    "other person": "person",
    "bike": "bicycle",
    "motor": "motorcycle",
    "traffic light": "traffic_light",
    "traffic sign": "traffic_sign",
    "stop sign": "traffic_sign",
}

TR_NAMES = {
    "person": "İnsan",
    "bicycle": "Bisiklet",
    "car": "Otomobil",
    "motorcycle": "Motosiklet",
    "airplane": "Uçak",
    "bus": "Otobüs",
    "train": "Tren",
    "truck": "Kamyon",
    "boat": "Tekne",
    "traffic_light": "Trafik Işığı",
    "fire_hydrant": "Yangın Musluğu",
    "traffic_sign": "Trafik Levhası",
    "parking_meter": "Parkmetre",
    "bench": "Bank",
    "bird": "Kuş",
    "cat": "Kedi",
    "dog": "Köpek",
    "horse": "At",
    "sheep": "Koyun",
    "cow": "İnek",
    "elephant": "Fil",
    "bear": "Ayı",
    "zebra": "Zebra",
    "giraffe": "Zürafa",
    "backpack": "Sırt Çantası",
    "umbrella": "Şemsiye",
    "handbag": "El Çantası",
    "tie": "Kravat",
    "suitcase": "Bavul",
    "bottle": "Şişe",
    "wine_glass": "Kadeh",
    "cup": "Bardak",
    "fork": "Çatal",
    "knife": "Bıçak",
    "spoon": "Kaşık",
    "bowl": "Kase",
    "chair": "Sandalye",
    "couch": "Koltuk",
    "potted_plant": "Saksı Bitkisi",
    "bed": "Yatak",
    "dining_table": "Yemek Masası",
    "tv": "Televizyon",
    "laptop": "Dizüstü Bilgisayar",
    "mouse": "Fare",
    "remote": "Kumanda",
    "keyboard": "Klavye",
    "cell_phone": "Cep Telefonu",
    "book": "Kitap",
    "clock": "Saat",
}

# İlk 20.000 görseldeki Class ID sırasını birebir korumak için sabit şema listeleri
INITIAL_PREFIX_NAMES = [
    "pedestrian", "rider", "car", "truck", "bus",
    "train", "motorcycle", "bicycle", "traffic light", "traffic sign"
]

COCO_RAW_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
]


def clamp(val: float) -> float:
    return max(0.0, min(1.0, float(val)))


def save_classids_json(name_to_id, id_to_info, saved_coco, total_boxes):
    all_ids = list(name_to_id.values())
    assert len(all_ids) == len(set(all_ids)), "HATA: Tekrar eden Class ID tespit edildi!"

    active_classes = sum(1 for info in id_to_info.values() if info["instance_count"] > 0)

    payload = {
        "metadata": {
            "project": "UltraSight",
            "dataset_source": "detection-datasets/coco (100% Pure COCO)",
            "coordinate_format": "normalized_xyxy",
            "coordinate_order": ["class_id", "x_min", "y_min", "x_max", "y_max"],
            "txt_line_format": "dosya_adi: class_id,x_min,y_min,x_max,y_max | class_id,x_min,y_min,x_max,y_max",
            "total_images": saved_coco,
            "total_bounding_boxes": total_boxes,
            "active_coco_classes": active_classes,
            "total_id_slots": len(name_to_id),
            "collision_verified": True,
        },
        "name_to_id": name_to_id,
        "id_to_class": id_to_info,
    }
    with open(CLASSIDS_JSON_PATH, "w", encoding="utf-8") as jf:
        json.dump(payload, jf, ensure_ascii=False, indent=2)


def main():
    name_to_id = {}
    id_to_info = {}

    def register_class(raw_name: str, active: bool = True) -> int:
        cleaned = raw_name.lower().strip()
        canonical = SYNONYMS.get(cleaned, cleaned.replace(" ", "_"))
        if canonical not in name_to_id:
            new_id = len(name_to_id)
            name_to_id[canonical] = new_id
            id_to_info[str(new_id)] = {
                "id": new_id,
                "name": canonical,
                "tr_name": TR_NAMES.get(canonical, canonical),
                "source": f"coco:{raw_name}" if active else "reserved_slot (unused)",
                "instance_count": 0,
            }
        elif active:
            cid = str(name_to_id[canonical])
            id_to_info[cid]["source"] = f"coco:{raw_name}"
        return name_to_id[canonical]

    for p_name in INITIAL_PREFIX_NAMES:
        register_class(p_name, active=False)
    for c_name in COCO_RAW_NAMES:
        register_class(c_name, active=True)

    # Mevcut labels.txt satırlarını doğrula ve koru
    valid_lines = []
    saved_coco = 0
    total_boxes = 0

    if os.path.exists(LABELS_TXT_PATH):
        with open(LABELS_TXT_PATH, "r", encoding="utf-8") as rf:
            for line in rf:
                line = line.strip()
                if ": " not in line:
                    continue
                fname, boxes_part = line.split(": ", 1)
                if not fname.startswith("coco_"):
                    continue

                img_path = os.path.join(IMAGES_DIR, fname)
                if not os.path.exists(img_path) or os.path.getsize(img_path) == 0:
                    continue

                boxes = boxes_part.split(" | ")
                parsed_ok = True
                for b in boxes:
                    parts = b.split(",")
                    if len(parts) != 5 or not parts[0].isdigit():
                        parsed_ok = False
                        break
                if not parsed_ok:
                    continue

                for b in boxes:
                    cid = b.split(",")[0]
                    if cid in id_to_info:
                        id_to_info[cid]["instance_count"] += 1
                    total_boxes += 1

                valid_lines.append(line)
                saved_coco += 1

    with open(LABELS_TXT_PATH, "w", encoding="utf-8") as wf:
        for vl in valid_lines:
            wf.write(vl + "\n")

    print(f"Mevcut durum -> {saved_coco} COCO görseli ve {total_boxes} etiket korundu.")

    if saved_coco >= COCO_TARGET:
        save_classids_json(name_to_id, id_to_info, saved_coco, total_boxes)
        print(f"Hedef ({COCO_TARGET} görsel) zaten tamamlanmış!")
        return

    print("Parquet paket listesi alınıyor...")
    api = HfApi()
    repo_files = api.list_repo_files(repo_id=REPO_ID, repo_type="dataset")
    train_shards = sorted([f for f in repo_files if "train-" in f and f.endswith(".parquet")])

    avg_per_shard = TOTAL_COCO_TRAIN_IMAGES / len(train_shards)
    shards_to_skip = int((saved_coco * 1.05) // avg_per_shard)
    target_shards = train_shards[shards_to_skip:]

    print(f"Toplam {len(train_shards)} paketten ilk {shards_to_skip} paket indirilmeden atlandı.")
    print(f"Kalan paketlerden indirme başlıyor ({saved_coco} -> {COCO_TARGET})...")

    with open(LABELS_TXT_PATH, "a", encoding="utf-8") as txt_file:
        pbar = tqdm(total=COCO_TARGET, initial=saved_coco, desc="COCO Toplam")

        for shard_idx, shard_rel_path in enumerate(target_shards, start=shards_to_skip + 1):
            if saved_coco >= COCO_TARGET:
                break

            local_parquet = hf_hub_download(
                repo_id=REPO_ID,
                filename=shard_rel_path,
                repo_type="dataset",
                local_dir=TEMP_PARQUET_DIR,
            )

            pf = pq.ParquetFile(local_parquet)
            for batch in pf.iter_batches(batch_size=256):
                if saved_coco >= COCO_TARGET:
                    break

                for row in batch.to_pylist():
                    if saved_coco >= COCO_TARGET:
                        break

                    objs = row.get("objects") or {}
                    bboxes = objs.get("bbox") or []
                    cats = objs.get("category") or []
                    if not bboxes:
                        continue

                    img_data = row.get("image") or {}
                    img_bytes = img_data.get("bytes")
                    if not img_bytes:
                        continue

                    img = PILImage.open(io.BytesIO(img_bytes))
                    w = float(row.get("width") or img.width)
                    h = float(row.get("height") or img.height)
                    if w <= 0 or h <= 0:
                        continue

                    box_strings = []
                    for bbox, cat_idx in zip(bboxes, cats):
                        x_min = clamp(bbox[0] / w)
                        y_min = clamp(bbox[1] / h)
                        x_max = clamp(bbox[2] / w)
                        y_max = clamp(bbox[3] / h)
                        if x_max <= x_min or y_max <= y_min:
                            continue

                        raw_label = COCO_RAW_NAMES[int(cat_idx)]
                        unified_id = register_class(raw_label, active=True)
                        id_to_info[str(unified_id)]["instance_count"] += 1
                        total_boxes += 1
                        box_strings.append(f"{unified_id},{x_min:.6f},{y_min:.6f},{x_max:.6f},{y_max:.6f}")

                    if not box_strings:
                        continue

                    filename = f"coco_{saved_coco:06d}.jpg"
                    img.convert("RGB").save(os.path.join(IMAGES_DIR, filename), quality=92)
                    txt_file.write(f"{filename}: {' | '.join(box_strings)}\n")

                    saved_coco += 1
                    pbar.update(1)

                    if saved_coco % 2500 == 0:
                        txt_file.flush()
                        save_classids_json(name_to_id, id_to_info, saved_coco, total_boxes)

            # İşlenen geçici parquet dosyasını sil (disk dolmasını önler)
            del pf
            if os.path.exists(local_parquet):
                os.remove(local_parquet)

        pbar.close()

    # Geçici klasörü temizle
    shutil.rmtree(TEMP_PARQUET_DIR, ignore_errors=True)

    save_classids_json(name_to_id, id_to_info, saved_coco, total_boxes)
    print(f"\nTamamlandı! Toplam {saved_coco} saf COCO görseli ve {total_boxes} etiket hazır.")
    print(f"- Görseller      : {IMAGES_DIR}")
    print(f"- Etiketler      : {LABELS_TXT_PATH}")
    print(f"- Sınıf Haritası : {CLASSIDS_JSON_PATH}")


if __name__ == "__main__":
    main()