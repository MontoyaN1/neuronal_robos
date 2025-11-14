import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model  # type: ignore
from tensorflow.keras.optimizers import Adam  # type: ignore
from tensorflow.keras.applications import EfficientNetB0  # type: ignore
from tensorflow.keras.regularizers import l2  # type: ignore


class RobosDeteccionNN:
    def __init__(
        self,
        input_shape=(224, 224, 3),
        num_classes=2,
        learning_rate=0.0001,
        use_pretrained=True,
    ):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.use_pretrained = use_pretrained
        self.model = self.build_model(learning_rate)

    def build_model(self, learning_rate):
        """Arquitectura mejorada para clasificación de robos"""

        inputs = layers.Input(shape=self.input_shape)

        if self.use_pretrained:
            # Usar transfer learning con EfficientNet (recomendado)
            base_model = EfficientNetB0(
                include_top=False,
                weights="imagenet",
                input_shape=self.input_shape,
                pooling="avg",
            )
            base_model.trainable = False  # Congelar inicialmente

            x = base_model(inputs, training=False)
            x = layers.Dense(128, activation="relu", kernel_regularizer=l2(0.01))(x)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(0.5)(x)

        else:
            # CNN personalizada (tu arquitectura mejorada)
            x = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(inputs)
            x = layers.BatchNormalization()(x)
            x = layers.MaxPooling2D((2, 2))(x)
            x = layers.Dropout(0.3)(x)

            x = layers.Conv2D(64, (3, 3), activation="relu", padding="same")(x)
            x = layers.BatchNormalization()(x)
            x = layers.MaxPooling2D((2, 2))(x)
            x = layers.Dropout(0.3)(x)

            x = layers.Conv2D(128, (3, 3), activation="relu", padding="same")(x)
            x = layers.BatchNormalization()(x)
            x = layers.MaxPooling2D((2, 2))(x)
            x = layers.Dropout(0.4)(x)

            x = layers.GlobalAveragePooling2D()(x)  # Mejor que Flatten()

        # Capas fully connected
        x = layers.Dense(64, activation="relu", kernel_regularizer=l2(0.01))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)

        # Capa de salida
        outputs = layers.Dense(self.num_classes, activation="softmax")(x)

        model = Model(inputs=inputs, outputs=outputs)

        model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss="categorical_crossentropy",
            metrics=["accuracy", "precision", "recall"],
        )

        return model

    def train(self, train_generator, val_generator, epochs=50, callbacks=None):
        """Método de entrenamiento mejorado"""
        if callbacks is None:
            callbacks = [
                tf.keras.callbacks.EarlyStopping(
                    patience=10, restore_best_weights=True
                ),
                tf.keras.callbacks.ReduceLROnPlateau(patience=5, factor=0.5),
                tf.keras.callbacks.ModelCheckpoint(
                    "best_robbery_model.h5", save_best_only=True, monitor="val_loss"
                ),
            ]

        history = self.model.fit(
            train_generator,
            epochs=epochs,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=1,
        )

        # Fine-tuning si usamos transfer learning
        if self.use_pretrained:
            self.fine_tune(train_generator, val_generator)

        return history

    def fine_tune(self, train_generator, val_generator, fine_tune_epochs=20):
        """Fine-tuning para modelos pre-entrenados"""
        # Descongelar capas finales
        for layer in self.model.layers[-10:]:
            if not isinstance(layer, layers.BatchNormalization):
                layer.trainable = True

        # Recompilar con learning rate más bajo
        self.model.compile(
            optimizer=Adam(learning_rate=0.00001),  # LR más bajo para fine-tuning
            loss="categorical_crossentropy",
            metrics=["accuracy", "precision", "recall"],
        )

        # Entrenar solo algunas épocas más
        history_ft = self.model.fit(
            train_generator,
            epochs=fine_tune_epochs,
            validation_data=val_generator,
            verbose=1,
        )

        return history_ft

    def preprocess_frame(self, frame):
        """Preprocesar frame para inferencia"""
        frame = cv2.resize(frame, (self.input_shape[1], self.input_shape[0]))
        frame = frame.astype("float32") / 255.0

        # Aumentar dimensión del batch
        return np.expand_dims(frame, axis=0)

    def predict_robbery(self, frame, threshold=0.7):
        """Predecir si hay robo con threshold configurable"""
        processed_frame = self.preprocess_frame(frame)
        prediction = self.model.predict(processed_frame, verbose=0)

        prob_robo = prediction[0][1]  # Probabilidad de clase "robo"
        is_robbery = prob_robo > threshold

        return {
            "is_robbery": is_robbery,
            "confidence": prob_robo,
            "probabilities": prediction[0],
        }

    def save_model(self, filepath):
        """Guardar modelo"""
        self.model.save(filepath)
        print(f"Modelo guardado en: {filepath}")

    def load_model(self, filepath):
        """Cargar modelo"""
        self.model = tf.keras.models.load_model(filepath)
        print(f"Modelo cargado de: {filepath}")
