 Clasificador de Imágenes (Avión, Coche, Barco)

 1. Resumen del ProyectoEste proyecto implementa un clasificador de imágenes basado en Transfer Learning para identificar tres categorías del dataset CIFAR-10: Aviones, Automóviles y Barcos.
  Utilizamos la arquitectura MobileNetV2 (pre-entrenada en ImageNet) como base y la adaptamos a solo 3 clases.
  logrando una alta precisión (~90%) con un tiempo de entrenamiento mínimo. 
  El modelo se ha empaquetado como una aplicación web interactiva usando Gradio para una fácil demostración y uso
  CaracterísticaDetalleModeloMobileNetV2 (congelado) + Capas DensasTécnicaTransfer Learning (Deep Learning)DatasetCIFAR-10 (filtrado y balanceado)Implementación WebGradio

  2. Estructura del ProyectoEl repositorio incluye los siguientes archivos clave:cifar10-transfer-learning-app/
├── app.py                    
├── saved_model/
│   └── cifar_classifier.h5     
├── requirements.txt            
└── model_notebook.ipynb        


 3. Ejecución y Uso de la AplicaciónSigue estos pasos para ejecutar la aplicación web en tu entorno local.
    PrerrequisitosNecesitas tener Python 3 y pip instalados en tu sistema.
    Configuración del Entorno VirtualAbre tu terminal y navega hasta la carpeta raíz del proyecto (cifar10-transfer-learning-app).
    Crea un entorno virtual (recomendado):Bashpython3 -m venv venv
    Activa el entorno virtual:Bashsource venv/bin/activate 
    Instalación de DependenciasInstala todas las librerías necesarias (TensorFlow, Gradio, etc.) listadas en el archivo requirements.txt:Bashpip install -r requirements.txt
    Ejecución del Servidor WebUna vez que todas las librerías estén instaladas, ejecuta el script principal:Bashpython app.py
    El servidor Gradio se iniciará y proporcionará una URL local en la terminal, típicamente:Running on local URL: http://127.0.0.1:7860Abre esta URL en tu navegador y sube una imagen para probar el clasificador.📉 4. Resultados del EntrenamientoEl modelo fue entrenado en 10 épocas, logrando una alta precisión en las tres clases.(IMPORTANTE: Reemplaza los siguientes valores de la tabla con los números reales que obtuviste en tu Celda 4 de Colab. No olvides reemplazar el valor del Accuracy Global.)ClasePrecisionRecallF1-ScoreSoporteAvión0.850.900.871000Coche0.960.950.961000Barco0.870.800.831000Accuracy Global~0.89Notas:La baja resolución de las imágenes de CIFAR-10 (32x32) es un factor limitante que lleva a confusión, especialmente entre Barco y Avión.La clase Coche fue la más fácil de clasificar, logrando la mayor precisión y recall.🤝 
5. Contacto y ContribucionesSi tienes preguntas sobre el código o deseas sugerir mejoras, no dudes en contactarme o abrir una Issue en este repositorio.