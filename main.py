import cv2
import numpy as np
from ultralytics import YOLO
import tensorflow as tf
from tensorflow.keras import layers # type: ignore

class SistemaDeteccionRobos:
    def __init__(self, input_shape=(224, 224, 3)):
        self.input_shape = input_shape
        self.cap = None
        
        # Cargar YOLO pre-entrenado - ¡NO necesita entrenamiento!
        self.yolo_model = YOLO("yolo11n.pt")  # Descarga automáticamente
        print("YOLO cargado correctamente (pre-entrenado)")
        
        # Tu modelo para clasificar si es robo o no (esto SÍ necesita entrenamiento)
        self.robbery_classifier = self.build_robbery_classifier()
        
    def build_robbery_classifier(self):
        """Modelo para clasificar si hay robo - Este SÍ necesita entrenamiento"""
        # Por ahora es un modelo dummy - lo entrenarás después
        model = tf.keras.Sequential([
            layers.Dense(64, activation='relu', input_shape=(10,)),  # placeholder
            layers.Dense(2, activation='softmax')
        ])
        model.compile(optimizer='adam', loss='categorical_crossentropy')
        return model
    
    def detectar_personas_yolo(self, frame):
        """Usar YOLO pre-entrenado para detectar personas"""
        results = self.yolo_model(frame, verbose=False)
        
        personas = []
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # class 0 es 'person' en COCO
                if int(box.cls) == 0 and box.conf > 0.5:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = box.conf.cpu().numpy()[0]
                    
                    personas.append({
                        'bbox': (int(x1), int(y1), int(x2-x1), int(y2-y1)),
                        'confidence': float(conf),
                        'center': (int((x1+x2)/2), int((y1+y2)/2))
                    })
        
        return personas
    
    def analizar_interacciones(self, personas, frame):
        """Analizar si las interacciones indican robo"""
        if len(personas) < 2:
            return False, "Normal - Menos de 2 personas"
        
        # Lógica simple de análisis
        for i, p1 in enumerate(personas):
            for j, p2 in enumerate(personas[i+1:], i+1):
                x1, y1 = p1['center']
                x2, y2 = p2['center']
                
                distancia = np.sqrt((x2-x1)**2 + (y2-y1)**2)
                
                # Si están muy cerca y se mueven rápido (aquí simplificado)
                if distancia < 100:
                    return True, "Alerta - Posible forcejeo"
        
        return False, "Normal - Sin comportamientos sospechosos"
    
    def iniciar_camara(self, camara_id=0):
        self.cap = cv2.VideoCapture(camara_id)
        if not self.cap.isOpened():
            raise Exception("No se pudo acceder a la cámara")
        print("Cámara iniciada correctamente")
    
    def ejecutar_deteccion(self):
        if not self.cap:
            self.iniciar_camara()
        
        print("Sistema activo - YOLO pre-entrenado detectando personas...")
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            # Detectar personas con YOLO pre-entrenado
            personas = self.detectar_personas_yolo(frame)
            
            # Analizar interacciones
            alerta, mensaje = self.analizar_interacciones(personas, frame)
            
            # Dibujar resultados
            self.dibujar_resultados(frame, personas, alerta, mensaje)
            
            cv2.imshow('Deteccion de Robos - YOLO', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        self.cerrar_camara()
    
    def dibujar_resultados(self, frame, personas, alerta, mensaje):
        for persona in personas:
            x, y, w, h = persona['bbox']
            color = (0, 0, 255) if alerta else (0, 255, 0)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, f'Persona: {persona["confidence"]:.2f}', 
                       (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        color_texto = (0, 0, 255) if alerta else (0, 255, 0)
        cv2.putText(frame, mensaje, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color_texto, 2)
        cv2.putText(frame, f'Personas: {len(personas)}', (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    def cerrar_camara(self):
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()

# Uso
if __name__ == "__main__":
    sistema = SistemaDeteccionRobos()
    sistema.iniciar_camara()
    sistema.ejecutar_deteccion()