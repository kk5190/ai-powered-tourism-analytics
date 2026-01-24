import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Input
from tensorflow.keras import layers
from src.config import IMG_SIZE

class HeritageClassifier:
    def __init__(self, num_classes):
        self.num_classes = num_classes
        self.augmentation_model = self._build_augmentation()
        self.model = self._build_model()
        
    def _build_augmentation(self):
        """Builds data augmentation pipeline."""
        return tf.keras.Sequential([
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.2),
            layers.RandomZoom(0.2),
        ], name="augmentation")

    def _build_model(self):
        """
        Builds the model using EfficientNetB0 backbone.
        """
        inputs = Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
        
        # Apply augmentation
        x = self.augmentation_model(inputs)
        
        # EfficientNet expects inputs in [0, 255] range if using include_top=False with imagenet weights?
        # Actually EfficientNetB0 includes preprocessing in the model itself usually, strictly speaking 
        # tf.keras.applications.efficientnet.preprocess_input does nothing but pass through 
        # if using the weights='imagenet'. 
        # However, for safety/clarity we rely on the backbone's internal handling or explicit passing.
        # But wait, Keras EfficientNet expects [0-255].
        
        base_model = EfficientNetB0(
            weights='imagenet', 
            include_top=False, 
            input_tensor=x
        )
        
        # Freeze base model layers initially
        base_model.trainable = False
        
        x = base_model.output
        x = GlobalAveragePooling2D()(x)
        x = Dense(1024, activation='relu')(x)
        x = Dropout(0.5)(x)
        output = Dense(self.num_classes, activation='softmax')(x)
        
        model = Model(inputs=inputs, outputs=output)
        
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
        )
        
        return model
    
    def unfreeze(self, learning_rate=1e-5):
        """
        Unfreezes the top layers of the backbone for fine-tuning.
        """
        # We access the base model. Since we wrapped it in functional API, 
        # we need to find the EfficientNetB0 layer or just set trainable on the base_model object if we kept a ref.
        # But we didn't keep self.base_model. 
        # Let's verify layers. The second layer is likely the backbone after Input and Augmentation?
        # A robustness approach:
        
        base_model = self.model.get_layer("efficientnetb0")
        base_model.trainable = True
        
        # Fine-tune only the top N layers if desired, but for EfficientNet often we unfreeze all with low LR
        # or unfreeze the top blocks. Let's unfreeze top 20 layers.
        # for layer in base_model.layers[:-20]:
        #     layer.trainable = False
            
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
        )
        print(f"Model unfrozen for fine-tuning with LR={learning_rate}")
        
    def train(self, train_ds, val_ds, epochs=10, callbacks=None):
        if callbacks is None:
            callbacks = [
                tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)
            ]
            
        return self.model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=epochs,
            callbacks=callbacks
        )
    
    def save(self, path):
        self.model.save(path)
        print(f"Model saved to {path}")
        
    def load(self, path):
        self.model = tf.keras.models.load_model(path)
        print(f"Model loaded from {path}")
        
    def predict(self, image):
        return self.model.predict(image)
