import tensorflow as tf
import numpy as np
import os
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import load_model, Sequential
from tensorflow.keras.applications import MobileNetV2 
from tensorflow.keras.layers import Flatten, Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam
import gradio as gr
from PIL import Image

# --- PARÁMETROS GLOBALES ---
IMAGE_SIZE = (32, 32) 
TARGET_NAMES = ['airplane', 'automobile', 'ship']
NUM_CLASSES = len(TARGET_NAMES)

MODEL_PATH = 'saved_model/cifar_classifier.h5' 

# ==============================================================================
# 1. CARGA DEL MODELO
# ==============================================================================

def create_model():
    """Recrear la arquitectura del modelo para cargar los pesos correctamente."""
    # Crear la misma arquitectura que se usó en el entrenamiento
    input_tensor = Input(shape=(32, 32, 3))
    
    # Cargar el modelo base MobileNetV2
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_tensor=input_tensor,
    )
    base_model.trainable = False
    
    # Construir el modelo completo
    model = Sequential([
        base_model,
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.3),
        Dense(NUM_CLASSES, activation='softmax')
    ])
    
    # Compilar el modelo
    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

# Cargar el modelo guardado
try:
    # Recrear la arquitectura y cargar los pesos
    model = create_model()
    model.load_weights(MODEL_PATH)
    print(f"\n Modelo cargado correctamente para la aplicación web desde {MODEL_PATH}")
except Exception as e:
    print(f"\n ERROR al cargar el modelo desde {MODEL_PATH}:")
    print("Asegúrate de que el archivo 'cifar_classifier.h5' existe dentro de la carpeta 'saved_model'.")
    print(f"Error detallado: {e}")
    # Si la carga falla, no se puede iniciar la aplicación web.
    exit() 


# ==============================================================================
# 2. FUNCIÓN DE PREDICCIÓN
# ==============================================================================

def classify_cifar_image(input_img):
    """Clasifica una imagen subida por el usuario y devuelve las probabilidades para cada clase."""
    
    # 1. Redimensionar y convertir a array
    img_resized = input_img.resize(IMAGE_SIZE)
    img_array = np.array(img_resized, dtype=float)
    
    # 2. Asegurar 3 canales (RGB)
    if img_array.ndim == 2:
        img_array = np.stack((img_array,)*3, axis=-1)

    # 3. Añadir Batch Dimension y Preprocesar para MobileNetV2
    img_expanded = np.expand_dims(img_array, axis=0)
    img_processed = preprocess_input(img_expanded)
    
    # 4. Predicción
    predictions = model.predict(img_processed, verbose=0)[0]
    
    # 5. Formatear para Gradio
    confidences = {TARGET_NAMES[i]: float(predictions[i]) for i in range(NUM_CLASSES)}
    return confidences

# ==============================================================================
# 3. LANZAMIENTO DE LA INTERFAZ WEB (GRADIO)
# ==============================================================================

if __name__ == '__main__':
    # La aplicación solo se lanza si el modelo se cargó exitosamente (sin llegar al exit())
    title = "Clasificador de Imágenes (Coche, Avión, Barco)"
    description = "Modelo de Transfer Learning (MobileNetV2) entrenado en el dataset CIFAR-10."

    print("\n--- Lanzando Interfaz Web Gradio ---")
    gr.Interface(
        fn=classify_cifar_image, 
        inputs=gr.Image(type="pil", label="Sube una Imagen (Idealmente 32x32)"), 
        outputs=gr.Label(num_top_classes=3, label="Predicción y Confianza"), 
        title=title,
        description=description,
        allow_flagging="never"
    ).launch()