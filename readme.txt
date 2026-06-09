# Integrantes del laboratorio:

* Héctor Hernández C.I: 31618219
* Julián Díaz C.I: 31771742
* Tachiro Rivas C.I: 31771782
* Iván Martínez C.I: 31577429
* Gladys Hurtado C.I: 32410410
* Miguel Rodriguez C.I: 31034073
* Karla Venero C.I: 31742599
* Eliannys Lopez C.I: 31781126

##

# Modelo 1 face-recognition:  
    Se basa en una red neuronal convolucional (CNN) profunda que 
transforman la geometría facial en vectores únicos (embeddings) 
o datos biométricos.  El proceso implica detección, alineamiento, ajuste de 
iluminación y extracción de características, seguido de una comparación 
matemática con una base de datos de referencia en milisegundos. 

##

# Modelo 2 MobilenetV2 – PlantVillage Dataset:
El modelo MobileNetV2 es una red neuronal convolucional ligera y eficiente, 
preentrenada en ImageNet, utilizada para la detección de enfermedades en 
plantas mediante el dataset PlantVillage.  Este enfoque aprovecha el aprendizaje
 por transferencia para clasificar imágenes de hojas 
 (como tomate, papa y pimiento) con alta precisión, siendo ideal para 
 espliegues en dispositivos móviles o sistemas embebidos debido a su bajo 
 costo computacional.

##

# Modelo 3 DenseNet 121: 
DenseNet-121 es una red neuronal convolucional de 121 capas que destaca en el 
diagnóstico automático de patologías torácicas gracias a su arquitectura de 
conectividad densa, donde cada capa recibe como entrada la concatenación de 
todas las salidas anteriores.  Esto permite una reutilización eficiente de 
características y una propagación de gradientes más estable, logrando alta 
precisión con solo ~8 millones de parámetros (significativamente menos que 
ResNet-50 o VGG-19).