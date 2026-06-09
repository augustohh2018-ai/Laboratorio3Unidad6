import torchxrayvision as xrv
import skimage.io
import torch
import os

def evaluar_radiografia(ruta_imagen):
    print(f"🩻 Procesando la imagen: {ruta_imagen}...")
    
    img = skimage.io.imread(ruta_imagen)
    
    img = xrv.utils.load_image(ruta_imagen)
    
    img = torch.from_numpy(img).unsqueeze(0) 
    
    print("🧠 Cargando modelo DenseNet-121 preentrenado en CPU...")
    model = xrv.models.DenseNet(weights="densenet121-res224-all")
    model.eval()
    
    with torch.no_grad():
        outputs = model(img)
        
    resultados = dict(zip(model.pathologies, outputs[0].to("cpu").numpy()))
    return resultados

if __name__ == "__main__":
    archivo_prueba = "test_radiografia.jpg"
    
    if os.path.exists(archivo_prueba):
        try:
            diagnostico = evaluar_radiografia(archivo_prueba)
            
            print("\n📊 REPORTE CLÍNICO DE PATOLOGÍAS DETECTADAS (Top 5):")
            print("-" * 50)
            
            # Ordenar de mayor a menor probabilidad y mostrar las 5 principales
            top_patologias = sorted(diagnostico.items(), key=lambda x: x[1], reverse=True)[:5]
            for patologia, score in top_patologias:
                # El score de torchxrayvision representa una aproximación logística del modelo
                print(f" * {patologia.capitalize():<20} -> Probabilidad: {max(0.0, score) * 100:.2f}%")
            print("-" * 50)
            
        except Exception as e:
            print(f"❌ Ocurrió un error al procesar la radiografía: {e}")
    else:
        print(f"\n⚠️ El contenedor está listo, pero no se encontró el archivo '{archivo_prueba}' en el directorio.")
        print("Asegúrate de montar el volumen correctamente pasando la imagen de prueba.")
