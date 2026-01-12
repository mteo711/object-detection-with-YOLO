import json
from transformers import YolosImageProcessor, YolosForObjectDetection
from PIL import Image, ImageDraw
import torch

# Percorso dell'immagine in ingresso
base_path = "C:/xampp/htdocs/esameprincipi/"
file_name = "immagini/" + "gabbiani1.jpeg"  # Cambia con il nome dell'immagine che desideri
image_path = base_path + file_name

# Carica l'immagine
image = Image.open(image_path)

# Carica il modello YOLOS e il processore
model = YolosForObjectDetection.from_pretrained("hustvl/yolos-tiny")
image_processor = YolosImageProcessor.from_pretrained("hustvl/yolos-tiny")

# Pre-elaborazione dell'immagine e inferenza
inputs = image_processor(images=image, return_tensors="pt")
outputs = model(**inputs)

# Previsione e bounding box
target_sizes = torch.tensor([image.size[::-1]])
results = image_processor.post_process_object_detection(
    outputs, threshold=0.9, target_sizes=target_sizes
)[0]

# Disegna i bounding box sull'immagine
draw = ImageDraw.Draw(image)
detection_details = []  # Lista per memorizzare i dettagli dei rilevamenti

for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
    if score.item() < 0.9:
        continue  # Ignora i rilevamenti con score inferiore a 0.9

    # Crea i dettagli rilevati
    box = [round(i, 2) for i in box.tolist()]
    x_min, y_min, x_max, y_max = box
    detection_details.append({
        "label": model.config.id2label[label.item()],
        "score": round(score.item(), 2),
        "box": box
    })
    # Disegna il bounding box sull'immagine
    draw.rectangle(((x_min, y_min), (x_max, y_max)), outline="red", width=2)

# Salva l'immagine elaborata
output_image_path = base_path + "output_image.jpg"
image.save(output_image_path)

# Salva i dettagli in un file JSON
json_file_path = base_path + "detection_details.json"
with open(json_file_path, "w", encoding="utf-8") as json_file:
    json.dump(detection_details, json_file, ensure_ascii=False, indent=4)

print(f"Immagine elaborata salvata in: {output_image_path}")
print(f"Dettagli salvati in: {json_file_path}")