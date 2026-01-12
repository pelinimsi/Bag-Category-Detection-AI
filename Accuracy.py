import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Test verisinin yolu ve etiketler
test_dir = "ProcessedDataset/test"
labels = ["Sirt", "Bilgisayar", "Kol"]

# Eğitilmiş modeli yükle
model = load_model("Model.h5")

# Tahmin ve accuracy hesaplama
def calculate_test_accuracy(model, test_dir, labels):
    correct = 0
    total = 0

    for true_label in labels:
        klasor_yolu = os.path.join(test_dir, true_label)
        for dosya in os.listdir(klasor_yolu):
            dosya_yolu = os.path.join(klasor_yolu, dosya)

            # Görseli oku ve modele uygun hale getir
            img = cv2.imread(dosya_yolu)
            img = cv2.resize(img, (150, 150))
            img = np.expand_dims(img, axis=0) 

            # Tahmini yap
            prediction = model.predict(img)
            predicted_index = np.argmax(prediction)
            predicted_label = labels[predicted_index]

            # Doğruluk kontrolü
            if predicted_label == true_label:
                correct += 1
            total += 1

    accuracy = correct / total if total > 0 else 0
    print(f"Test Accuracy: {accuracy:.2%}")

# Fonksiyonu çağır
calculate_test_accuracy(model, test_dir, labels)
