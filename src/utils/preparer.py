import os
import json
import pandas as pd
import shutil
from sklearn.model_selection import train_test_split
from .preprocess import ImagePreprocessor, VideoFrameExtractor
from .extractor import YOLOFeatureExtractor


class DatasetPreparer:
    """Preparar dataset completo para entrenamiento"""

    def __init__(self, output_base_dir="data/processed"):
        self.output_base_dir = output_base_dir
        self.feature_extractor = YOLOFeatureExtractor()
        self.image_preprocessor = ImagePreprocessor()
        self.setup_directories()

    def setup_directories(self):
        """Crear estructura de directorios"""
        directories = [
            "images/train/robo",
            "images/train/no_robo",
            "images/val/robo",
            "images/val/no_robo",
            "images/test/robo",
            "images/test/no_robo",
            "features",
            "splits",
        ]

        for directory in directories:
            os.makedirs(os.path.join(self.output_base_dir, directory), exist_ok=True)

    def prepare_dataset(self, raw_images_dir, raw_videos_dir, labels_mapping):
        """
        Preparar dataset completo desde imágenes y videos crudos

        Args:
            raw_images_dir: Directorio con imágenes crudas
            raw_videos_dir: Directorio con videos crudos
            labels_mapping: Diccionario {nombre_archivo: etiqueta}
        """
        dataset_records = []

        # Procesar imágenes
        if os.path.exists(raw_images_dir):
            print("Procesando imágenes...")
            dataset_records.extend(
                self._process_raw_images(raw_images_dir, labels_mapping)
            )

        # Procesar videos
        if os.path.exists(raw_videos_dir):
            print("Procesando videos...")
            dataset_records.extend(
                self._process_raw_videos(raw_videos_dir, labels_mapping)
            )

        # Crear CSV con todos los registros
        self._create_dataset_csv(dataset_records)

        # Crear splits de entrenamiento
        self._create_train_val_splits(dataset_records)

        return dataset_records

    def _process_raw_images(self, raw_images_dir, labels_mapping):
        """Procesar imágenes crudas"""
        records = []

        for img_file in os.listdir(raw_images_dir):
            if img_file.lower().endswith((".png", ".jpg", ".jpeg")):
                img_path = os.path.join(raw_images_dir, img_file)

                # Obtener etiqueta (por nombre de archivo o carpeta)
                label = self._get_label_for_file(img_file, labels_mapping)
                if label is None:
                    continue

                # Preprocesar imagen
                processed_image = self.image_preprocessor.load_image(img_path)
                processed_image = self.image_preprocessor.resize_image(
                    processed_image, (224, 224)
                )
                processed_image = self.image_preprocessor.normalize_image(
                    processed_image
                )

                # Extraer características con YOLO
                features = self.feature_extractor.extract_features_from_image(img_path)

                # Guardar imagen procesada
                output_path = self._save_processed_image(
                    processed_image, label, img_file
                )

                # Crear registro
                record = {
                    "image_path": output_path,
                    "label": label,
                    "source_file": img_file,
                    "num_personas": features["num_personas"],
                    "distancias_promedio": features["distancias_promedio"],
                    "confianza_promedio": features["confianza_promedio"],
                    "split": "",  # Se asignará después
                }
                records.append(record)

        return records

    def _process_raw_videos(self, raw_videos_dir, labels_mapping, frames_per_second=1):
        """Procesar videos crudos extrayendo frames"""
        records = []

        for video_file in os.listdir(raw_videos_dir):
            if video_file.lower().endswith((".mp4", ".avi", ".mov")):
                video_path = os.path.join(raw_videos_dir, video_file)

                # Obtener etiqueta
                label = self._get_label_for_file(video_file, labels_mapping)
                if label is None:
                    continue

                # Extraer frames
                frames_dir = os.path.join(
                    self.output_base_dir, "temp_frames", video_file
                )
                num_frames = VideoFrameExtractor.extract_frames(
                    video_path, frames_dir, frames_per_second
                )

                print(f"Extraídos {num_frames} frames de {video_file}")

                # Procesar cada frame
                for frame_file in os.listdir(frames_dir):
                    frame_path = os.path.join(frames_dir, frame_file)

                    print(f"Path del frame: {frame_path}")

                    # Procesar frame como imagen
                    frame_records = self._process_raw_images(
                        frames_dir, {frame_file: label}
                    )
                    records.extend(frame_records)

                # Limpiar frames temporales
                shutil.rmtree(frames_dir)

        return records

    def _get_label_for_file(self, filename, labels_mapping):
        """Obtener etiqueta para un archivo"""
        # Por nombre exacto
        if filename in labels_mapping:
            return labels_mapping[filename]

        # Por patrón (ej: "robo_*.jpg")
        for pattern, label in labels_mapping.items():
            if pattern.endswith("*") and filename.startswith(pattern[:-1]):
                return label

        return None

    def _save_processed_image(self, image, label, original_filename):
        """Guardar imagen procesada y retornar ruta"""
        # Por ahora guardar sin split, se organizará después
        temp_dir = os.path.join(self.output_base_dir, "images", "temp")
        os.makedirs(temp_dir, exist_ok=True)

        output_path = os.path.join(temp_dir, f"{label}_{original_filename}")

        # Des-normalizar para guardar (convertir de float [0,1] a uint8 [0,255])
        image_to_save = (image * 255).astype("uint8")
        self.image_preprocessor.save_image(image_to_save, output_path)

        return output_path

    def _create_dataset_csv(self, dataset_records):
        """Crear CSV principal del dataset"""
        df = pd.DataFrame(dataset_records)
        csv_path = os.path.join(self.output_base_dir, "dataset.csv")
        df.to_csv(csv_path, index=False)
        print(f"Dataset CSV creado: {csv_path} con {len(df)} registros")

        # Guardar características en JSON también
        features_path = os.path.join(
            self.output_base_dir, "features", "all_features.json"
        )
        with open(features_path, "w") as f:
            json.dump(dataset_records, f, indent=2)

    def _create_train_val_splits(self, dataset_records, train_ratio=0.7, val_ratio=0.2):
        """Crear splits de entrenamiento, validación y test"""
        df = pd.DataFrame(dataset_records)

        # Separar por clases para mantener balance
        robos_df = df[df["label"] == "robo"]
        no_robos_df = df[df["label"] == "no_robo"]

        # Crear splits para cada clase
        robos_train, robos_temp = train_test_split(
            robos_df, train_size=train_ratio, random_state=42
        )
        robos_val, robos_test = train_test_split(
            robos_temp, test_size=0.5, random_state=42
        )

        no_robos_train, no_robos_temp = train_test_split(
            no_robos_df, train_size=train_ratio, random_state=42
        )
        no_robos_val, no_robos_test = train_test_split(
            no_robos_temp, test_size=0.5, random_state=42
        )

        # Asignar splits
        splits = {
            "train": pd.concat([robos_train, no_robos_train]),
            "val": pd.concat([robos_val, no_robos_val]),
            "test": pd.concat([robos_test, no_robos_test]),
        }

        # Mover imágenes a directorios correspondientes y actualizar rutas
        for split_name, split_df in splits.items():
            self._organize_images_by_split(split_df, split_name)

        # Guardar CSVs de splits
        for split_name, split_df in splits.items():
            split_csv_path = os.path.join(
                self.output_base_dir, "splits", f"{split_name}.csv"
            )
            split_df.to_csv(split_csv_path, index=False)
            print(f"Split {split_name}: {len(split_df)} registros")

    def _organize_images_by_split(self, split_df, split_name):
        """Mover imágenes a sus directorios de split correspondientes"""
        for _, row in split_df.iterrows():
            old_path = row["image_path"]
            label = row["label"]
            filename = os.path.basename(old_path)

            # Nuevo path organizado
            new_dir = os.path.join(self.output_base_dir, "images", split_name, label)
            os.makedirs(new_dir, exist_ok=True)
            new_path = os.path.join(new_dir, filename)

            # Mover archivo
            if os.path.exists(old_path):
                shutil.move(old_path, new_path)

            # Actualizar ruta en el DataFrame
            split_df.loc[split_df["image_path"] == old_path, "image_path"] = new_path
