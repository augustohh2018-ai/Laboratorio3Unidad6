import os
import urllib.request
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from info_enfermedades import INFO_ENFERMEDADES


MODEL_URL = "https://huggingface.co/Daksh159/plant-disease-mobilenetv2/resolve/main/mobilenetv2_plant.pth"
MODEL_PATH = "mobilenetv2_plant.pth"
IMAGE_TEST = "test_hoja.jpg"

# Las 38 clases oficiales en el orden exacto en el que fue entrenado este modelo específico
CLASES = [
    "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust", "Apple___healthy",
    "Blueberry___healthy", "Cherry___Powdery_mildew", "Cherry___healthy",
    "Corn___Cercospora_leaf_spot Gray_leaf_spot", "Corn___Common_rust", "Corn___Northern_Leaf_Blight", "Corn___healthy",
    "Grape___Black_rot", "Grape___Esca_(Black_Measles)", "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)", "Peach___Bacterial_spot", "Peach___healthy",
    "Pepper,_bell___Bacterial_spot", "Pepper,_bell___healthy", "Potato___Early_blight", "Potato___Late_blight", "Potato___healthy",
    "Raspberry___healthy", "Soybean___healthy", "Squash___Powdery_mildew", "Strawberry___Leaf_scorch", "Strawberry___healthy",
    "Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___Late_blight", "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot", "Tomato___Spider_mites Two-spotted_spider_mite", "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus", "Tomato___healthy"
]

def descargar_modelo_real():
    if not os.path.exists(MODEL_PATH):
        print("📥 Descargando modelo experto de Hugging Face (MobileNetV2)... Esto puede tomar un momento.")
   
        opener = urllib.request.build_opener()
        opener.addheaders = [('User-agent', 'Mozilla/5.0')]
        urllib.request.install_opener(opener)
        
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("✅ ¡Modelo real descargado con éxito!")

def cargar_modelo():

    model = models.mobilenet_v2(weights=None)

    model.classifier = torch.nn.Sequential(
        torch.nn.Dropout(p=0.2, inplace=False),
        torch.nn.Sequential(
            torch.nn.Identity(), # Capa de paso vacía para encajar con el índice .1
            torch.nn.Linear(model.last_channel, len(CLASES)) # Aquí va el Linear final (.1.1)
        )
    )
    
    state_dict = torch.load(MODEL_PATH, map_location=torch.device('cpu'))

    model.load_state_dict(state_dict)
    model.eval()
    return model

def preprocesar_imagen(ruta_imagen):
    transformacion = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    imagen = Image.open(ruta_imagen).convert("RGB")
    return transformacion(imagen).unsqueeze(0)

def ejecutar_diagnostico():
    if not os.path.exists(IMAGE_TEST):
        print(f"❌ Error: Por favor coloca una imagen llamada '{IMAGE_TEST}' en la carpeta para poder probar.")
        return

    descargar_modelo_real()
    
    print("🧠 Cargando modelo experto en memoria...")
    model = cargar_modelo()
    
    print(f"📸 Procesando la imagen '{IMAGE_TEST}'...")
    tensor_img = preprocesar_imagen(IMAGE_TEST)
    
    print("🔬 Realizando identificación y diagnóstico experto...")
    with torch.no_grad():
        salidas = model(tensor_img)
        probabilidades = torch.nn.functional.softmax(salidas[0], dim=0)
        indice_predicho = probabilidades.argmax().item()
    
    clase_detectada = CLASES[indice_predicho]
    confianza = probabilidades[indice_predicho].item() * 100
    
    print("\n" + "="*60)
    print("📋 REPORTE FITOSANITARIO AUTOMÁTICO")
    print("="*60)
    
    if clase_detectada in INFO_ENFERMEDADES:
        info = INFO_ENFERMEDADES[clase_detectada]
        print(f"🌱 Cultivo Identificado:  {info['cultivo']}")
        print(f"🏥 Diagnóstico Médico:    {info['condicion']}")
        print(f"🚨 Nivel de Severidad:   {info['severidad']}")
        print(f"🎯 Certeza del Análisis:  {confianza:.2f}%")
        print("-"*60)
        print(f"📝 Descripción del Problema:\n{info['descripcion']}")
        print("-"*60)
        print("🛠️ Acciones e Intervenciones Recomendadas:")
        for i, accion in enumerate(info['acciones'], 1):
            print(f"  {i}. {accion}")
            
    else:
        cultivo, enfermedad = clase_detectada.split("___")
        enfermedad_limpia = enfermedad.replace("_", " ")
        print(f"🌱 Cultivo: {cultivo}")
        print(f"🏥 Estado:  {enfermedad_limpia}")
        print(f"🎯 Certeza: {confianza:.2f}%")
        
    print("="*60 + "\n")

if __name__ == "__main__":
    ejecutar_diagnostico()