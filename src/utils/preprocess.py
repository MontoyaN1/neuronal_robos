import os
import cv2


class ImagePreprocessor:
    """Preprocesamiento básico de imágenes"""

    @staticmethod
    def resize_image(image, size=(224, 224)):
        return cv2.resize(image, size)

    @staticmethod
    def normalize_image(image):
        return image.astype("float32") / 255.0

    @staticmethod
    def load_image(image_path):
        return cv2.imread(image_path)

    @staticmethod
    def save_image(image, output_path):
        cv2.imwrite(output_path, image)


class VideoFrameExtractor:
    """Extracción de frames de videos"""

    @staticmethod
    def extract_frames(video_path, output_dir, frames_per_second=1):
        """Extraer frames de un video"""
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_interval = int(fps / frames_per_second)

        frame_count = 0
        saved_count = 0

        os.makedirs(output_dir, exist_ok=True)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % frame_interval == 0:
                frame_filename = os.path.join(
                    output_dir, f"frame_{saved_count:06d}.jpg"
                )
                cv2.imwrite(frame_filename, frame)
                saved_count += 1

            frame_count += 1

        cap.release()
        return saved_count

    @staticmethod
    def extract_all_frames(video_path, output_dir):
        """Extraer todos los frames de un video"""
        return VideoFrameExtractor.extract_frames(
            video_path, output_dir, frames_per_second=30
        )
