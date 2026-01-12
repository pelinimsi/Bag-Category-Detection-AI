import os
import shutil
import random

# Klasör yolu
base_dir = "Dataset"
output_dir = "ProcessedDataset"
split_ratio = 0.03  # %3 test verisi

# Eğer çıkış klasörü varsa sıfırla
if os.path.exists(output_dir):
    shutil.rmtree(output_dir)

# Her bir kategoriyi işle
for category in os.listdir(base_dir):
    category_path = os.path.join(base_dir, category)
    if not os.path.isdir(category_path):
        continue

    # Resimleri karıştır
    images = os.listdir(category_path)
    random.shuffle(images)

    # Train/test böl
    test_size = int(len(images) * split_ratio)
    test_images = images[:test_size]
    train_images = images[test_size:]

    for split_name, split_images in [('train', train_images), ('test', test_images)]:
        output_path = os.path.join(output_dir, split_name, category)
        os.makedirs(output_path, exist_ok=True)
        for i, image_name in enumerate(split_images, start=1):
            src = os.path.join(category_path, image_name)
            dst = os.path.join(output_path, f"{i}.jpg")
            shutil.copy(src, dst)
