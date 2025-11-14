import numpy as np
from ultralytics import YOLO

class YOLOFeatureExtractor:
    """Extraer características usando YOLO"""
    
    def __init__(self, model_path="yolo11n.pt"):
        self.yolo_model = YOLO(model_path)
    
    def extract_features_from_image(self, image_path):
        """Extraer características de una imagen"""
        results = self.yolo_model(image_path, verbose=False)
        return self._process_yolo_results(results)
    
    def extract_features_from_frame(self, frame):
        """Extraer características de un frame numpy"""
        results = self.yolo_model(frame, verbose=False)
        return self._process_yolo_results(results)
    
    def _process_yolo_results(self, results):
        """Procesar resultados de YOLO y extraer características"""
        features = {
            'num_personas': 0,
            'personas': [],
            'distancias_promedio': 0,
            'areas_personas': [],
            'confianza_promedio': 0
        }
        
        all_centers = []
        all_confidences = []
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                if int(box.cls) == 0:  # Persona
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = box.conf.cpu().numpy()[0]
                    
                    center_x = (x1 + x2) / 2
                    center_y = (y1 + y2) / 2
                    width = x2 - x1
                    height = y2 - y1
                    area = width * height
                    
                    features['num_personas'] += 1
                    all_centers.append((center_x, center_y))
                    all_confidences.append(conf)
                    features['areas_personas'].append(area)
                    
                    features['personas'].append({
                        'bbox': (x1, y1, x2, y2),
                        'center': (center_x, center_y),
                        'area': area,
                        'confidence': conf
                    })
        
        # Calcular distancias entre personas
        if len(all_centers) >= 2:
            distances = []
            for i in range(len(all_centers)):
                for j in range(i + 1, len(all_centers)):
                    dist = self._calculate_distance(all_centers[i], all_centers[j])
                    distances.append(dist)
            features['distancias_promedio'] = np.mean(distances) if distances else 0
        
        features['confianza_promedio'] = np.mean(all_confidences) if all_confidences else 0
        
        return features
    
    def _calculate_distance(self, point1, point2):
        """Calcular distancia euclidiana entre dos puntos"""
        return np.sqrt((point2[0] - point1[0])**2 + (point2[1] - point1[1])**2)