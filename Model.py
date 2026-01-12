import os
import cv2
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense

ana_dizin_yolu = "ProcessedDataset/train"

labels = ["Sirt", "Bilgisayar", "Kol"]

egitim_verileri = []
etiketler = []

for sinif_index, sinif in enumerate(labels):
    klasor_yolu = os.path.join(ana_dizin_yolu, sinif)
    
    for dosya in os.listdir(klasor_yolu):
        dosya_yolu = os.path.join(klasor_yolu, dosya)
        
        foto = cv2.imread(dosya_yolu)
        foto = cv2.resize(foto, (150, 150))

        egitim_verileri.append(foto)

        etiket = [0] * len(labels)
        etiket[sinif_index] = 1
        etiketler.append(etiket)

egitim_verileri = np.array(egitim_verileri)
etiketler = np.array(etiketler)

model = Sequential([

    Conv2D(50, (3, 3), activation='relu', input_shape=(150, 150, 3)),
    MaxPooling2D(2, 2),

    Conv2D(100, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Conv2D(200, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Conv2D(400, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Flatten(),
    Dense(500, activation='relu'),
    Dense(3, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

model.fit(egitim_verileri, etiketler, epochs=80, batch_size=32)

model.save("TestModel.h5")
