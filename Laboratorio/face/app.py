import face_recognition
import os

def analizar_rostros():
    ref_path = "referencia.jpeg"
    test_path = "buscar.jpeg"

    if not os.path.exists(ref_path) or not os.path.exists(test_path):
        print("❌ Error: Asegúrate de tener 'referencia.jpeg' y 'buscar.jpeg' en la carpeta.")
        return

    print("📸 Cargando imágenes...")

    imagen_referencia = face_recognition.load_image_file(ref_path)
    imagen_test = face_recognition.load_image_file(test_path)

    print("🧠 Extrayendo características faciales (Encodings)...")

    encoding_ref = face_recognition.face_encodings(imagen_referencia)
    encoding_test = face_recognition.face_encodings(imagen_test)

    if len(encoding_ref) == 0:
        print("❌ No se detectó ningún rostro en la imagen de referencia.")
        return
    if len(encoding_test) == 0:
        print("❌ No se detectó ningún rostro en la imagen de prueba.")
        return

    print("⚖️ Comparando rostros...")

    resultado = face_recognition.compare_faces([encoding_ref[0]], encoding_test[0])
    distancia = face_recognition.face_distance([encoding_ref[0]], encoding_test[0])

    print("\n--- RESULTADO ---")
    if resultado[0]:
        print(f"✅ ¡COINCIDENCIA DETECTADA! Es la misma persona. (Distancia: {distancia[0]:.4f})")
    else:
        print(f"👤 No coinciden. Son personas diferentes. (Distancia: {distancia[0]:.4f})")

if __name__ == "__main__":
    analizar_rostros()