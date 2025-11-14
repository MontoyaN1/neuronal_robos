from robos_model import RobosDeteccionNN
from utils.preprocess import DataGenerator


def main():
    # Configuración
    INPUT_SHAPE = (224, 224, 3)
    BATCH_SIZE = 32
    EPOCHS = 50

    # Preparar datos
    train_gen = DataGenerator("data/splits/train", batch_size=BATCH_SIZE)
    val_gen = DataGenerator("data/splits/val", batch_size=BATCH_SIZE)

    # Crear y entrenar modelo
    model = RobosDeteccionNN(
        input_shape=INPUT_SHAPE,
        num_classes=2,
        use_pretrained=True,  # Recomendado para empezar
    )

    # Entrenar
    history = model.train(train_gen, val_gen, epochs=EPOCHS)

    if history:
        print("Historial creado correctamente")

    # Guardar modelo
    model.save_model("models/robbery_detection_final.h5")


if __name__ == "__main__":
    main()
